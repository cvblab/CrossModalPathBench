import os
import sys
from tqdm import tqdm
from collections.abc import Iterable

from src.data.gdc import GDCWrapper
from src.data.load_data import load_wsi, prepare_csv
import src.models.models as model_utils
from src.patching.patch_extractor import PatchExtractor

from config.config import MODEL_DICT

import torch
import numpy as np
import pandas as pd
from openslide.lowlevel import OpenSlideUnsupportedFormatError
from prometheus_client import (
    start_http_server,
    Counter,
    push_to_gateway,
    CollectorRegistry,
)


class Pipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        store_path: str,
        patch_sizes: Iterable[int],
        tcga_wsi_report_dataframe: str = None,
        wsi_directory: str = None,
        report_dataframe: str = None,
        create_if_not_exists: bool = True,
        use_cuda: bool = True,
        enable_observability: bool = False,
        exporter_port: int = 9090,
        **kwargs,
    ):
        """
        Constructor of class Embedder, a wrapper that implements generating embeddings and storing them.
        1.- Embeds the WSIs downloaded via API calls to GDC, and the associated report (skips if None is passed).
        2.- Embeds WSIs stored in wsi_drectory (skips if None is passed).
        3.- Embeds reports given in report_dataframe (skips if None is passed).

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to extract embeddings.
        :param store_path: Path to store the embeddings (recommended absolute path)
        :param patch_sizes: Iterable of ints representing the patch_size
        :param tcga_wsi_report_dataframe: Path to a DataFrame containing two columns: 1.- 'slide_id' which are TCGA slide ids, 2.- 'report' the associated report of the slide.
        the columns must necessarily exist, and the rest will not be used.
        :param wsi_directory: Directory where raw WSIs are stored.
        :param report_dataframe: Path to a DataFrame containing two columns: 1.- 'report_id' which is the ID of the report, the Embedder will use the ID to store the embedding, so make
        sure they are unique. 2.- 'report' The raw report text sequence. The columns must necessarily exist, and the rest will not be used.
        :param create_if_not_exists: Whether to create store_path directory in case it doesn't exist. Discouraged to use when doing distributed pipeline
        :param use_cuda: Whether to use cuda to generate the embeddings
        :param enable_observability: Whether enable observability tools (Grafana)

        :type models_to_use: Iterable[str]
        :type store_path: str | pathlib.PosixPath
        :type patch_sizes: Iterable[int]
        :type tcga_wsi_report_dataframe: str
        :type wsi_directory: str | pathlib.PosixPath
        :type report_dataframe: str
        :type create_if_not_exists: bool
        :type use_cuda: bool
        :type enable_observability: bool
        """

        # Check args
        if tcga_wsi_report_dataframe is not None:
            if not isinstance(tcga_wsi_report_dataframe, str):
                raise TypeError(
                    f"'tcga_wsi_report_dataframe' must be a str, got {type(tcga_wsi_report_dataframe)}"
                )
            if not os.path.exists(tcga_wsi_report_dataframe):
                raise FileNotFoundError(
                    f"{tcga_wsi_report_dataframe} path does not exist, make sure it is an absolute path"
                )

        if report_dataframe is not None:
            if not isinstance(report_dataframe, str):
                raise TypeError(
                    f"'report_dataframe' must be a str, got {type(report_dataframe)}"
                )
            if not os.path.exists(report_dataframe):
                raise FileNotFoundError(
                    f"{report_dataframe} path does not exist, make sure it is an absolute path"
                )

        if wsi_directory is not None:
            if not isinstance(wsi_directory, str):
                raise TypeError(
                    f"'wsi_directory' must be of type 'str', got {type(wsi_directory)}"
                )
            if not os.path.exists(wsi_directory):
                raise FileNotFoundError(
                    f"{wsi_directory} path does not exist, make sure it is an absolute path"
                )

        if not isinstance(store_path, str):
            raise TypeError(
                f"'store_path' must be of type 'str', got {type(store_path)}"
            )

        if not isinstance(models_to_use, Iterable):
            raise TypeError(
                f"'models_to_use' must be an iterable, got {type(models_to_use)}"
            )
        if not all([isinstance(elem, str) for elem in models_to_use]):
            raise ValueError("'models_to_use' must be list of strings")

        if not isinstance(patch_sizes, Iterable):
            raise TypeError(
                f"'patch_sizes' must be an Iterable, got {type(patch_sizes)}"
            )
        if not all([isinstance(elem, int) for elem in patch_sizes]):
            raise ValueError(
                f"'patch_sizes' must be a contain integers {type(patch_sizes)}"
            )

        if not isinstance(create_if_not_exists, bool):
            raise TypeError(
                f"'create_if_not_exists' must be of type 'bool', got {type(create_if_not_exists)}"
            )
        if not isinstance(use_cuda, bool):
            raise TypeError(f"'use_cuda' must be of type 'bool', got {type(use_cuda)}")
        if not isinstance(enable_observability, bool):
            raise TypeError(
                f"'enable_observability' must be of type 'bool', got {type(enable_observability)}"
            )
        if not isinstance(exporter_port, int):
            raise TypeError(
                f"'exporter_port' must be of type 'int', got {type(exporter_port)}"
            )

        # Check if store path exists and create if create_if_not_exists=True
        if not os.path.exists(store_path):
            if create_if_not_exists:
                os.makedirs(name=store_path, exist_ok=True)
            else:
                raise FileNotFoundError(
                    f"{store_path} does not exist, make sure you mapped the directory correctly and gave an absolute path"
                )

        # Remove whitespace and lowercase, to avoid case sensitive errors
        models_to_use = [model.strip().lower() for model in models_to_use]

        # Check if models are implemented, hashing in dictionary is faster than linear checking the keys
        for model in models_to_use:
            try:
                MODEL_DICT[model]
            except KeyError:
                raise ValueError(
                    f"model '{model}' is not implemented, available models are: {list(MODEL_DICT.keys())}"
                )

        # Attributes
        self.tcga_wsi_report_dataframe = (
            prepare_csv(tcga_wsi_report_dataframe)
            if tcga_wsi_report_dataframe is not None
            else None
        )
        self.wsi_directory = wsi_directory
        self.report_dataframe = (
            prepare_csv(report_dataframe) if report_dataframe is not None else None
        )

        self.models_to_use = models_to_use
        self.store_path = store_path
        self.patch_sizes = patch_sizes
        self.use_cuda = use_cuda

        # Arguments for Patch Extractor
        self.area_threshold = kwargs.get("area_threshold", 100)
        self.hole_area_threshold = kwargs.get("hole_area_threshold", 16)
        self.max_holes = kwargs.get("max_holes", 8)
        self.white_threshold = kwargs.get("white_threshold", 15)
        self.black_threshold = kwargs.get("black_threshold", 50)
        self.return_tensor = kwargs.get("return_tensor", True)

        # TODO: Enable TLS (certfile... etc)
        if enable_observability:
            self.registry = CollectorRegistry()

            self.wsi_counter = Counter(
                name="wsi_counter",
                documentation="The number of WSI processed so far",
                registry=self.registry,
            )
            self.report_counter = Counter(
                name="report_counter",
                documentation="The number of reports processed so far",
                registry=self.registry,
            )
            self.pipeline_finished = Counter(
                name="pipeline_finished",
                documentation="Sets value to 1 when pipeline is finished. Useful to trigger alerts.",
                registry=self.registry,
            )
            self.error_counter = Counter(
                name="error_counter",
                documentation="The number of errors so far",
                registry=self.registry,
            )
            start_http_server(port=exporter_port, addr="0.0.0.0")
        else:
            self.registry = None
            self.wsi_counter = None
            self.report_counter = None
            self.pipeline_finished = None
            self.error_counter = None

        # List containing the WSIs that could not be embedded (due to errors in download)
        self.error_logs = {"file_or_object": [], "error_type": []}

        return

    def _create_store_paths(self) -> None:
        """
        Creates store paths for coords, patch embeddings and report_embeddings
        """

        for patch_size in self.patch_sizes:
            # e.g. 256x256
            patch_str = str(patch_size) + "x" + str(patch_size)

            os.makedirs(
                os.path.join(self.store_path, "coords", patch_str), exist_ok=True
            )
            for model in self.models_to_use:
                os.makedirs(
                    os.path.join(self.store_path, "patch_embeddings", model, patch_str),
                    exist_ok=True,
                )
                os.makedirs(
                    os.path.join(self.store_path, "report_embeddings", model),
                    exist_ok=True,
                )
        return

    def embed_patch(self, vision_encoder, patch: torch.Tensor):

        if self.use_cuda:
            return self.patch_embedding_function(vision_encoder, patch.to("cuda"))
        else:
            return self.patch_embedding_function(vision_encoder, patch)

    def embed_report(self, text_encoder, tokenizer, report: str):

        # Tokenize
        report = tokenizer(
            report,
            max_length=1024,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        if self.use_cuda:
            return self.report_embedding_function(
                text_encoder, tokenized_report=report.to("cuda")
            )
        else:
            return self.report_embedding_function(text_encoder, tokenized_report=report)

    def set_embedding_function_reference(self, model_name: str) -> None:
        """
        Sets the embedding function depending on the model

        :param model_name: The model name
        :type model: str
        """

        if model_name == "keep":
            self.patch_embedding_function = model_utils.get_keep_patch_embeddings
            self.report_embedding_function = model_utils.get_keep_report_embeddings
        elif model_name == "wsi_llava":
            self.patch_embedding_function = model_utils.get_wsi_llava_patch_embeddings
            self.report_embedding_function = lambda *args: (
                None
            )  # We don't want the report
        else:
            raise NotImplementedError(
                f"Patch and report embedding functions for {model_name} not yet implemented, available are {list(MODEL_DICT.keys())}"
            )

        return

    # TODO: Separate patch embeddings and WSI embeddings
    # TODO: Process patches by batches
    def _process_tcga(self) -> None:
        """
        Processes the tcga_wsi_report_dataframe
        """
        # Disable gradients
        with torch.no_grad():
            for slide_id, report in zip(
                self.tcga_wsi_report_dataframe["slide_id"].values,
                self.tcga_wsi_report_dataframe["report"].values,
            ):
                # Download WSI in a temporary storage
                correct_download = GDCWrapper.download_wsi(
                    slide_id=slide_id,
                    dir_path=os.path.join(self.store_path, "temp"),
                    filename=slide_id,
                    # Usually there is no error when downloading, but just in case, we set the retries
                    max_retries=3,
                    create_if_not_exists=True,
                    check_md5_at_end=True,
                )

                # Something went wrong, do not abort pipeline, skip to next one
                if not correct_download:
                    print(
                        f"Error when downloading {slide_id}, skipping to next WSI",
                        file=sys.stderr,
                    )
                    self.error_logs["file_or_object"].append(slide_id)
                    self.error_logs["error_type"].append("MD5 Checksum error")

                    # If observability is on, increment error counter
                    if self.error_counter is not None:
                        self.error_counter.inc(1)
                        continue

                # Load WSI if everything went well
                wsi = load_wsi(
                    path=os.path.join(self.store_path, "temp", slide_id + ".svs")
                )

                # Iterate over implemented models
                for model_name in tqdm(
                    self.models_to_use,
                    desc="Iterating over models...",
                    total=len(self.models_to_use),
                ):
                    print(f"Current model {model_name}", file=sys.stdout)

                    # Set embedding function
                    self.set_embedding_function_reference(model_name)

                    # Get vision encoder
                    vision_encoder = model_utils.get_vision_encoder_from(
                        model_name=model_name, use_cuda=self.use_cuda
                    )

                    # Get text encoder and tokenizer
                    text_encoder = model_utils.get_text_encoder_from(
                        model_name=model_name, use_cuda=self.use_cuda
                    )
                    tokenizer = model_utils.get_tokenizer(model_name=model_name)

                    # If the WSI has an associated report, embed it
                    if report != "Unknown":
                        report_embedding = self.embed_report(
                            text_encoder, tokenizer, report
                        )

                        # Sometimes we return None since we don't want the report embedding, we don't save it in that case
                        if report_embedding is not None:
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    model_name,
                                    slide_id + "_report",
                                ),
                                arr=report_embedding,
                            )

                        if self.report_counter is not None:
                            self.report_counter.inc(1)

                    # Generate patches and embed
                    for patch_size in tqdm(
                        self.patch_sizes, desc="Extracting embeddings..."
                    ):
                        coords_list, patch_embedding_list = [], []
                        extractor = PatchExtractor(
                            area_threshold=self.area_threshold,
                            hole_area_threshold=self.hole_area_threshold,
                            max_holes=self.max_holes,
                            white_threshold=self.white_threshold,
                            black_threshold=self.black_threshold,
                            return_numpy=self.return_tensor,
                        )

                        for coords, patch in extractor.generate_patches(
                            wsi=wsi, patch_size=patch_size
                        ):
                            # Append coordinates of the patch
                            coords_list.append(coords)

                            (patch_embedding,) = self.embed_patch(vision_encoder, patch)
                            patch_embedding_list.append(patch_embedding)

                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)

                        # Store coordinates, patch embeddings and report embeddings
                        # First, create np arrays by stacking the lists
                        coords = np.stack(coords_list, axis=0)
                        patch_embedding_list = np.stack(patch_embedding_list, axis=0)

                        # Store embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path, "coords", patch_str, slide_id
                            ),
                            arr=coords,
                        )
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "patch_embeddings",
                                model_name,
                                patch_str,
                                slide_id,
                            ),
                            arr=patch_embedding_list,
                        )

                # Remove temporary WSI
                os.remove(path=os.path.join(self.store_path, "temp", slide_id + ".svs"))

                # If we enabled observability, export 1 more WSI processed
                if self.wsi_counter is not None:
                    self.wsi_counter.inc(1)

        return

    # TODO: Process patches by batches
    def _process_wsi_directory(self):
        """
        Processes the wsi_directory
        """
        with torch.no_grad():
            for model_index, model_name in enumerate(
                tqdm(
                    self.models_to_use,
                    desc="Iterating over models...",
                    total=len(self.models_to_use),
                )
            ):
                print(f"Current model {model_name}", file=sys.stdout)
                # Set embedding function
                self.set_embedding_function_reference(model_name)

                # For WSI processing we only need the vision part of each model
                vision_encoder = model_utils.get_vision_encoder_from(
                    model_name=model_name, use_cuda=self.use_cuda
                )

                for wsi_path in tqdm(
                    os.listdir(self.wsi_directory),
                    desc="Extracting embeddings from WSI directory...",
                ):
                    # Try to load
                    try:
                        # TODO: Overwrite_on_error fixed to false always?
                        wsi = load_wsi(
                            path=os.path.join(self.wsi_directory, wsi_path),
                            overwrite_on_error=False,
                        )

                    # In case of error, do not stop pipeline, just skip it
                    except OpenSlideUnsupportedFormatError:
                        print(
                            f"{wsi_path} is not a supported format by OpenSlide, cannot proceed",
                            file=sys.stderr,
                        )
                        self.error_logs["file_or_object"].append(wsi_path)
                        self.error_logs["error_type"].append(
                            "OpenSlideUnsupportedFormatError"
                        )

                        # If observability is on, increment error counter, also, don't count the same error twice, just on the first model
                        if self.error_counter is not None and model_index == 0:
                            self.error_counter.inc(1)

                        continue

                    except Exception as e:
                        raise e("Unexpected error")

                    # Generate patches and embed
                    for patch_size in self.patch_sizes:
                        coords_list, patch_embedding_list = [], []
                        extractor = PatchExtractor(
                            area_threshold=self.area_threshold,
                            hole_area_threshold=self.hole_area_threshold,
                            max_holes=self.max_holes,
                            white_threshold=self.white_threshold,
                            black_threshold=self.black_threshold,
                            return_tensor=self.return_tensor,
                        )
                        for coords, patch in extractor.generate_patches(
                            wsi=wsi, patch_size=patch_size
                        ):
                            # Append coordinates of the patch
                            coords_list.append(coords)

                            (patch_embedding,) = self.embed_patch(vision_encoder, patch)
                            patch_embedding_list.append(patch_embedding)

                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)

                        # Store coordinates, patch embeddings and report embeddings
                        # First, create np arrays by stacking the lists
                        coords = np.stack(coords_list, axis=0)
                        patch_embedding_list = np.stack(patch_embedding_list, axis=0)

                        # Store embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "coords",
                                patch_str,
                                "-".join(wsi_path.split(".")[:2]),
                            ),
                            arr=coords,
                        )
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "patch_embeddings",
                                model_name,
                                patch_str,
                                "-".join(wsi_path.split(".")[:2]),
                            ),
                            arr=patch_embedding_list,
                        )

                # If we enabled observability, export 1 more WSI processed
                if self.wsi_counter is not None:
                    self.wsi_counter.inc(1)

        return

    def _process_report_dataframe(self):
        """
        Processes the report_dataframe
        """
        with torch.no_grad():
            for model_name in MODEL_DICT.keys():
                # We don't want reports from wsi_llava
                if model_name == "wsi_llava":
                    continue

                # Set embedding function
                self.set_embedding_function_reference(model_name)

                # To process reports we only need the tokenizer and the text encoder of a model
                text_encoder = model_utils.get_text_encoder_from(
                    model_name=model_name, use_cuda=self.use_cuda
                )
                tokenizer = model_utils.get_tokenizer(model_name=model_name)

                for report_id, report in zip(
                    self.report_dataframe["report_id"].values,
                    self.report_dataframe["report"],
                ):
                    # Get report embedding and save it
                    report_embedding = self.embed_report(
                        text_encoder, tokenizer, report
                    )
                    np.save(
                        file=os.path.join(
                            self.store_path, "report_embeddings", model_name, report_id
                        ),
                        arr=report_embedding,
                    )

                # TODO: Instead of report_counter it must be model_counter
                # If we enabled observability, export 1 more report processed
                if self.report_counter is not None:
                    self.report_counter.inc(1)

        return

    def begin(self):
        """
        Launches the pipeline
        """

        # Create folders to store results
        self._create_store_paths()

        if self.tcga_wsi_report_dataframe is not None:
            self._process_tcga()

        if self.wsi_directory is not None:
            self._process_wsi_directory()

        if self.report_dataframe is not None:
            self._process_report_dataframe()

        # Prometheus doesn't have time to scrape the pipeline finishing, we push to gateway
        if self.pipeline_finished is not None:
            self.pipeline_finished.inc(1)
            push_to_gateway(
                gateway="localhost:9091",
                job=self.kwargs.get("PUSH_GATEWAY_JOB", "pipeline_push_gateway"),
                registry=self.registry,
            )

        # Write errors
        if len(self.error_logs) > 0:
            df = pd.DataFrame(data=self.error_logs)
            df.drop_duplicates(inplace=True)
            df.to_csv(self.store_path + "/errors.csv", index=False)

        return

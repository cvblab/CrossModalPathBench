import os
from tqdm_loggable.auto import tqdm
from typing import Optional
from pprint import pformat

from collections.abc import Iterable
import shutil
import logging


from src.data.gdc import GDCWrapper
from src.data.load_data import prepare_csv

import src.models.models as model_utils
import src.models.forwards as model_forwards

from src.patching.patch_extractor import PatchExtractor
from config.config import (
    MODEL_DICT,
    NO_TEXT_EMBEDDING,
    MISSING_REPORT_VALUE,
    PATCH_MODELS,
    SLIDE_MODELS,
    REPORT_MODELS,
    SPECIAL_CASE_MODELS,
)


import torch
from torch import from_numpy as torch_from_numpy
import numpy as np
import pandas as pd

# Clean memory
import gc
from torch.cuda import empty_cache as cuda_empty_cache

from prometheus_client import (
    start_http_server,
    Counter,
    push_to_gateway,
    CollectorRegistry,
    ProcessCollector,
    Gauge,
)


class Pipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        pipeline_store_path: str,
        patch_sizes: Iterable[int],
        devices: str,
        tcga_wsi_report_dataframe: Optional[str] = None,
        wsi_directories: Optional[Iterable[str]] = None,
        report_dataframe: Optional[str] = None,
        patch_batch_size: Optional[int] = 32,
        enable_observability: Optional[bool] = False,
        exporter_port: Optional[bool] = 9090,
        **kwargs,
    ):
        """
        Constructor of class Pipeline, a wrapper that implements generating embeddings and storing them. \n
        TCGA - Embeds the WSIs downloaded via API calls to GDC, and the associated report (skips if None is passed).\n
        WSI_DIRECTORY- Embeds WSIs stored in wsi_directories (skips if None is passed).\n
        REPORT_DATAFRAME- Embeds standalone reports given in report_dataframe (skips if None is passed).\n

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to extract embeddings.
        :param pipeline_store_path: Path to store the embeddings (recommended absolute path). If path doesn't exist, it will create it
        :param patch_sizes: Iterable of ints which are the patch_sizes.
        :param device: Device.
        :param tcga_wsi_report_dataframe: Path to a DataFrame necessarily containing two columns: 1.- 'slide_id' which are TCGA slide ids, 2.- 'report' the associated report of the slide.
        the columns must necessarily exist, and the rest will not be used.
        :param wsi_directories: Iterable of directories where raw WSIs are stored.
        :param report_dataframe: Path to a DataFrame necessarily containing two columns: 1.- 'report_id' which is the ID of the report, the Pipeline will use the ID to store the embedding, so make
        sure they are unique. 2.- 'report' The raw report text sequence. The columns must necessarily exist, and the rest will not be used.
        :param force_patching_at_20x: If the pipeline detects a slide is at 40x this will set downsample to 2 to ensure patching at 20x.
        :param slide_batch_size: How many slides to download from GDC as a batch.
        :param max_workers: How many parallel workers to download from GDC.
        :param max_retries: How many maximum retries in case a download from GDC fails.
        :param patch_batch_size: Batch size to feed the models.
        :param enable_observability: Whether enable observability tools (Prometheus).
        :param exporter_port: Port to which Prometheus will export metrics (only if enable_observability = True). If you run this inside a container remember to map the ports

        :type models_to_use: Iterable[str]
        :type pipeline_store_path: str | pathlib.PosixPath
        :type patch_sizes: Iterable[int]
        :type device: str
        :type tcga_wsi_report_dataframe: Optional[str] = None
        :type wsi_directories: Optional[Iterable[str | pathlib.PosixPath]] = None
        :type report_dataframe: Optional[str] = None
        :type force_patching_at_20x: Optional[bool] = False
        :type slide_batch_size: Optional[int] = 8
        :type max_workers: Optional[int] = 2
        :type max_retries: Optional[int] = 10
        :type patch_batch_size: Optional[int] = 32
        :type enable_observability: Optional[bool] = False
        :type exporter_port: Optional[int] = 9091
        """

        # Attributes
        self.models_to_use = models_to_use
        self.store_path = pipeline_store_path

        self.tcga_wsi_report_dataframe = (
            prepare_csv(tcga_wsi_report_dataframe)
            if tcga_wsi_report_dataframe is not None
            else None
        )

        self.wsi_directories = wsi_directories
        self.report_dataframe = (
            prepare_csv(report_dataframe) if report_dataframe is not None else None
        )

        # Slides Downloaded from TCGA are temporarily stored here
        self.pipeline_temp_path = "/pipeline_temp"
        self.patch_sizes = patch_sizes
        self.device = devices[0]  # For the sequential pipeline we only use 1 device

        # PatchExtractor
        self.patch_batch_size = patch_batch_size
        self.force_patching_at_20x = kwargs.get("force_patching_at_20x", False)
        self.force_downsample = kwargs.get("force_downsample", -1)

        # Model kwargs
        self.model_kwargs = {
            "musk_retrieval": kwargs.get("musk_retrieval", False),
            "save_virchow_embs": kwargs.get("save_virchow_embs", True),
        }

        self.save_patch_mean_pool_only = kwargs.get("save_patch_mean_pool_only", False)
        logging.info(f"Save mean pooling only - {self.save_patch_mean_pool_only}")

        # Virchow in models to use but not save embeddings? - Warning
        if (
            not self.model_kwargs["save_virchow_embs"]
            and "virchow" in self.models_to_use
            and "prism" not in self.models_to_use
        ):
            logging.warning(
                "SAVE_VIRCHOW_EMBS is set to False, but virchow is in the list of models to use, virchow will be removed from the list of models"
            )
            self.models_to_use.remove("virchow")

        logging.info(f"Model Kwargs: \n {pformat(self.model_kwargs)}")

        # Arguments for GDCWrapper
        self.max_retries = kwargs.get("max_retries", 10)
        self.slide_batch_size = kwargs.get("slide_batch_size", 8)
        self.max_workers = kwargs.get("max_workers", 2)

        # Error tracking
        self.errors = {"slide_id": [], "error": []}

        # Observability
        self.enable_observability = enable_observability
        if self.enable_observability:
            self.registry = CollectorRegistry()

            self.tcga_counter = Gauge(
                name="tcga_counter",
                documentation="The number of TCGA WSI processed so far",
                registry=self.registry,
            )

            self.directory_counter = Counter(
                name="directory_counter",
                documentation="The number of directories that have been processed so far",
                registry=self.registry,
            )

            self.directory_wsi_counter = Counter(
                name="directory_wsi_counter",
                documentation="The number of total WSIs that have been processed in the directories",
                registry=self.registry,
            )

            self.model_counter_report_df = Counter(
                name="model_counter_report_df",
                documentation="The number of models that have processed isolated reports",
                registry=self.registry,
            )

            self.error_counter = Counter(
                name="error_counter",
                documentation="The number of errors so far",
                registry=self.registry,
            )

            self.step = Gauge(
                name="pipeline_step",
                documentation="Pipeline step (0 - TCGA, 1 - wsi_directories, 2 - report dataframe)",
                registry=self.registry,
            )

            self.status = Gauge(
                name="pipeline_status",
                documentation="Pipeline status (0 - Building, 1 - Download, 2 - Processing, 3 - Finished)",
                registry=self.registry,
            )

            self.push_gateway_url = kwargs.get("push_gateway_url")
            self.push_gateway_job = kwargs.get("push_gateway_job")
            self.prom_server, self.prom_thread = start_http_server(
                port=exporter_port,
                addr=kwargs.get("bind_address"),
                registry=self.registry,
            )
            logging.info(f"Metrics server started on {exporter_port}")
            ProcessCollector(registry=self.registry)
            self.status.set(0)

        else:
            self.registry = None
            self.tcga_counter = None
            self.directory_counter = None
            self.directory_wsi_counter = None
            self.model_counter_report_df = None
            self.error_counter = None
            self.status = None
            self.push_gateway_url = None
            self.push_gateway_job = None

        return

    def _create_store_paths(self) -> None:
        """
        Creates store paths for coords, patch embeddings and report_embeddings
        """

        # Patch embeddings and coords
        for patch_size in self.patch_sizes:
            # e.g. 256x256
            patch_str = str(patch_size) + "x" + str(patch_size)

            # Make directory for coords
            os.makedirs(
                os.path.join(self.store_path, "coords", patch_str), exist_ok=True
            )

            # Make folder for patch models
            for model in [
                model for model in self.models_to_use if model in PATCH_MODELS
            ]:
                os.makedirs(
                    os.path.join(self.store_path, "patch_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # Make folders for slide models
            for model in [
                model for model in self.models_to_use if model in SLIDE_MODELS
            ]:
                os.makedirs(
                    os.path.join(self.store_path, "slide_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # Special cases, linear search is fine since there are few models
            for model in self.models_to_use:
                try:
                    dir_list = SPECIAL_CASE_MODELS[model]
                except KeyError:
                    continue  # noqa

                for folder, name in dir_list:
                    if folder == "report_embeddings":
                        os.makedirs(
                            os.path.join(self.store_path, folder, name),
                            exist_ok=True,
                        )
                    else:
                        os.makedirs(
                            os.path.join(self.store_path, folder, name, patch_str),
                            exist_ok=True,
                        )

        # Make folders for models that take text
        for model in [model for model in self.models_to_use if model in REPORT_MODELS]:
            os.makedirs(
                os.path.join(self.store_path, "report_embeddings", model),
                exist_ok=True,
            )

        # Temporary directory for TCGA slides
        os.makedirs(
            os.path.join(self.pipeline_temp_path),
            exist_ok=True,
        )

        return

    def embed_img(self, vision_encoder, patches: torch.Tensor, device: str):
        """Extract embeddings of a batch of patches"""
        return self.img_embedding_function(
            vision_encoder=vision_encoder,
            patch=patches,
            device=device,
            **self.model_kwargs,
        )

    def embed_report(
        self, model_name: str, text_encoder, tokenizer, text: str, device: str
    ):
        """Extract text embedding of a report"""
        if model_name == "titan" or model_name == "prism":
            # We process them separately
            return None

        # Tokenize
        tokenized_text = self.tokenizing_function(text, tokenizer, device)

        # Get text report
        return self.report_embedding_function(
            text_encoder,
            device=device,
            **tokenized_text,  # Unpack kwargs
        )

    @staticmethod
    def dummy_return_none(*args, **kwargs):
        return None

    def set_function_references(self, model_name: str) -> None:
        """
        Sets the embedding and tokenizing functions depending on the model

        :param model_name: The model name
        :type model: str
        :raises NotImplementedError: Model is not available
        """

        if model_name == "keep":
            self.img_embedding_function = model_forwards.get_patch_embeddings
            self.tokenizing_function = model_forwards.keep_tokenize
            self.report_embedding_function = model_forwards.get_keep_text_embeddings

        elif model_name == "plip":
            self.img_embedding_function = model_forwards.get_plip_patch_embeddings
            self.tokenizing_function = model_forwards.plip_tokenize
            self.report_embedding_function = model_forwards.get_plip_text_embeddings

        elif (
            model_name == "pathclip"
            or model_name == "biomedclip"
            or model_name == "quiltnet"
            or model_name == "pathor1"
        ):
            self.img_embedding_function = model_forwards.get_clip_patch_embeddings
            self.tokenizing_function = model_forwards.clip_tokenize
            self.report_embedding_function = model_forwards.get_clip_text_embeddings

        elif model_name == "conchv1":
            self.img_embedding_function = model_forwards.get_conchv1_patch_embeddings
            self.tokenizing_function = model_forwards.conchv1_tokenize
            self.report_embedding_function = model_forwards.get_conchv1_text_embeddings

        elif model_name == "conchv1_5":
            self.img_embedding_function = model_forwards.get_patch_embeddings
            self.tokenizing_function = (
                self.dummy_return_none
            )  # CONCHv1.5 doesn't have tokenizer
            self.report_embedding_function = (
                self.dummy_return_none
            )  # CONCHv1.5 doesn't have text encoder

        elif model_name == "virchow":
            self.img_embedding_function = model_forwards.get_virchow_patch_embeddings
            self.tokenizing_function = (
                self.dummy_return_none
            )  # Virchow doesn't have tokenizer
            self.report_embedding_function = (
                self.dummy_return_none
            )  # Virchow doesn't have text encoder

        elif model_name == "gigapath_patch":
            self.img_embedding_function = model_forwards.get_gigapath_patch_embeddings
            self.tokenizing_function = self.dummy_return_none
            self.report_embedding_function = self.dummy_return_none

        elif model_name == "histgen_dino":
            self.img_embedding_function = model_forwards.get_patch_embeddings
            self.tokenizing_function = self.dummy_return_none
            self.report_embedding_function = self.dummy_return_none

        elif model_name == "musk":
            self.img_embedding_function = model_forwards.get_musk_patch_embeddings
            self.tokenizing_function = model_forwards.musk_tokenize
            self.report_embedding_function = model_forwards.get_musk_text_embeddings

        elif model_name == "prism":
            self.img_embedding_function = model_forwards.get_prism_slide_embedding
            self.tokenizing_function = model_forwards.prism_tokenize
            self.report_embedding_function = model_forwards.get_prism_text_embeddings

        elif model_name == "titan":
            self.img_embedding_function = model_forwards.get_titan_slide_embedding
            self.tokenizing_function = model_forwards.titan_tokenize
            self.report_embedding_function = model_forwards.get_titan_text_embeddings

        elif model_name == "gigapath_slide":
            self.img_embedding_function = model_forwards.get_gigapath_slide_embedding
            self.tokenizing_function = self.dummy_return_none
            self.report_embedding_function = self.dummy_return_none
        else:
            raise NotImplementedError(
                f"Patch, tokenizing and report embedding functions for {model_name} not yet implemented, available are {list(MODEL_DICT.keys())}"
            )

        return

    def process_prism(
        self,
        vision_encoder,
        text_encoder,
        tokenizer,
        report: str,
        patch_str: str,
        slide_id: str,
        device: str,
    ):
        """
        Processes the embeddings for PRISM.
        """

        if vision_encoder is not None:
            # Load patch embeddings
            patch_embeddings = torch_from_numpy(
                np.load(
                    os.path.join(  # PRISM needs Virchow embeddings
                        self.store_path,
                        "patch_embeddings",
                        "virchow",
                        patch_str,
                        slide_id + ".npy",
                    )
                )
            )

            # Get slide embedding
            slide_embedding = self.img_embedding_function(
                vision_encoder, device, patch_embeddings
            )

            # Save embedding
            np.save(
                file=os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    patch_str,
                    slide_id,
                ),
                arr=slide_embedding,
            )

        if text_encoder is not None:
            # Tokenize
            tokenized_text = self.tokenizing_function(report, tokenizer, device)

            # Get report embedding, it's kind of a special case from PRISM, where we manually set kwargs
            report_embedding = self.report_embedding_function(
                text_encoder,
                input_ids=tokenized_text["input_ids"],
                device=device,
            )

            # Save report
            np.save(
                file=os.path.join(
                    self.store_path,
                    "report_embeddings",
                    "prism",
                    slide_id,
                ),
                arr=report_embedding,
            )

        # Delete Virchow patch embeddings if we said not to use them
        if not self.model_kwargs["save_virchow_embs"]:
            os.remove(
                os.path.join(  # PRISM needs Virchow embeddings
                    self.store_path,
                    "patch_embeddings",
                    "virchow",
                    patch_str,
                    slide_id + ".npy",
                )
            )
        return

    def process_titan(
        self,
        vision_encoder,
        text_encoder,
        tokenizer,
        report: str,
        patch_size: int,
        patch_str: str,
        slide_id: str,
        device: str,
    ):
        """
        Processes the embeddings for TITAN
        """

        # In case we only want the report
        if vision_encoder is not None:
            patch_embeddings = torch_from_numpy(
                np.load(
                    os.path.join(  # TITAN needs conch embeddings
                        self.store_path,
                        "patch_embeddings",
                        "conchv1_5",
                        patch_str,
                        slide_id + ".npy",
                    )
                )
            )

            # Titan also needs the coords
            coords = torch_from_numpy(
                np.load(
                    os.path.join(
                        self.store_path, "coords", patch_str, slide_id + ".npy"
                    )
                )
            )

            # Get slide embedding
            try:
                slide_embedding = self.img_embedding_function(
                    vision_encoder, device, patch_embeddings, coords, patch_size
                )
                np.save(
                    file=os.path.join(
                        self.store_path,
                        "slide_embeddings",
                        "titan",
                        patch_str,
                        slide_id,
                    ),
                    arr=slide_embedding,
                )

            # Some slides may have 1 patch, titan can't handle that
            except Exception as e:
                logging.error(
                    f"TITAN had an unexpected error processing {slide_id} - {e}"
                )

        if text_encoder is not None:
            # Tokenize
            tokenized_text = self.tokenizing_function(report, tokenizer, device)

            # Get report embedding
            report_embedding = self.report_embedding_function(
                text_encoder, **tokenized_text
            )

            # Save report
            np.save(
                file=os.path.join(
                    self.store_path,
                    "report_embeddings",
                    "titan",
                    slide_id,
                ),
                arr=report_embedding,
            )

        return

    def process_gigapath_slide(
        self,
        patch_size,
        patch_str: str,
        slide_id: str,
        device: str,
    ):
        """
        Processes the embeddings for Prov-Gigapath, it's a special case because to load the model we need to dynamically compute the slide grids
        """
        patch_embeddings = torch_from_numpy(
            np.load(
                os.path.join(  # Prov-Gigapath-slide needs conch embeddings Prov-Gigapath-patch
                    self.store_path,
                    "patch_embeddings",
                    "gigapath_patch",
                    patch_str,
                    slide_id + ".npy",
                )
            )
        )

        coords = np.load(
            os.path.join(self.store_path, "coords", patch_str, slide_id + ".npy")
        )

        vision_encoder = model_utils.load_gigapath_slide(patch_size, device)

        # Compute embedding and save
        slide_embedding = model_forwards.get_gigapath_slide_embedding(
            vision_encoder, device, patch_embeddings, coords
        )
        np.save(
            file=os.path.join(
                self.store_path,
                "slide_embeddings",
                "gigapath_slide",
                patch_str,
                slide_id,
            ),
            arr=slide_embedding,
        )

        return

    @torch.no_grad
    def _process_tcga(self) -> None:
        """
        Processes the tcga_wsi_report_dataframe
        """

        def batch_tcga_df(tcga_df, batch_size):
            """Helper function that returns batch of the tcga dataframe"""
            all_slide_ids = list(tcga_df["slide_id"].values)
            all_reports = list(tcga_df["report"].values)
            for i in range(0, len(tcga_df), batch_size):
                yield [
                    (slide_id, report)
                    for slide_id, report in zip(
                        all_slide_ids[i : i + batch_size],
                        all_reports[i : i + batch_size],
                    )
                ]

        wsi_count = 0
        # Get batches of slide ids and reports
        for batch in batch_tcga_df(
            self.tcga_wsi_report_dataframe, batch_size=self.slide_batch_size
        ):
            # Get slide ids and reports of the batch
            slide_ids = [elem[0] for elem in batch]
            reports = [elem[1] for elem in batch]

            # Attempt download
            if self.enable_observability:
                self.status.set(1)

            # Download batch of slides
            slide_uuids, error = GDCWrapper.parallel_download(
                slide_ids=slide_ids,
                dir_path=self.pipeline_temp_path,
                max_workers=self.max_workers,
                retries=self.max_retries,
            )

            if self.error_counter is not None and error:
                self.error_counter.inc(1)

            if self.enable_observability:
                self.status.set(2)

            # GDC-Client makes a directory with the name of the uuid and stores the .svs inside
            for slide_id, report, slide_uuid in zip(slide_ids, reports, slide_uuids):
                # Some slide uuids might be None (no file available)
                if slide_uuid is None:
                    wsi_count += 1
                    logging.error(
                        f"Skipping {slide_id} - file unavailable ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                    )

                    # Add error
                    self.errors["slide_id"].append(slide_id)
                    self.errors["error"].append(
                        "EmptyHitList - File unavailable in GDC"
                    )
                    if self.error_counter is not None:
                        self.error_counter.inc(1)
                    continue

                wsi_path = os.path.join(
                    self.pipeline_temp_path, slide_uuid, slide_id + ".svs"
                )

                # In rare cases, the slide_id at the dataframe is in lowercase but GDC downloads the file and puts the name in uppercase (and vice-versa)
                # In case wsi_path doesn't match we grab it directly from the temp folder
                if not os.path.exists(wsi_path):
                    files = [
                        elem
                        for elem in os.listdir(
                            os.path.join(self.pipeline_temp_path, slide_uuid)
                        )
                        if elem.endswith(".svs")
                    ]

                    # This in theory shouldn't be empty, but just in case.
                    if len(files) == 0:
                        logging.error(
                            f"{wsi_path} does not exist and wasn't found inside {self.pipeline_temp_path}, skipping"
                        )
                        continue

                    real_slide_id = files[0]
                    wsi_path = os.path.join(
                        self.pipeline_temp_path, slide_uuid, real_slide_id
                    )

                # Iterate over implemented models
                for model_name in tqdm(
                    self.models_to_use,
                    desc="Iterating over models...",
                    total=len(self.models_to_use),
                ):
                    # Load model
                    vision_encoder, img_transforms, text_encoder, tokenizer = (
                        model_utils.load_model(model_name, self.device)
                    )

                    # Set reference to processing functions
                    self.set_function_references(model_name)

                    # If the WSI has an associated report and we want to get text embedding
                    if text_encoder is not None and report != MISSING_REPORT_VALUE:
                        report_embedding = self.embed_report(
                            model_name, text_encoder, tokenizer, report, self.device
                        )

                        # When text_encoder is TITAN or PRISM we return a None
                        if report_embedding is not None:
                            np.save(
                                file=os.path.join(
                                    self.store_path,
                                    "report_embeddings",
                                    model_name,
                                    slide_id,
                                ),
                                arr=report_embedding,
                            )

                    # Generate patches and embed
                    for patch_size in tqdm(
                        self.patch_sizes, desc="Extracting embeddings..."
                    ):
                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)

                        # Check if file already exists to avoid overwriting
                        if os.path.exists(
                            os.path.join(
                                self.store_path,
                                "coords",
                                patch_str,
                                ".".join(slide_id.split(".")[:-1]) + ".npy",
                            )
                        ):
                            logging.warning(
                                f"{wsi_path} exists at {self.store_path}/coords/{patch_str}, SKIPPING"
                            )
                            continue

                        try:
                            coords_list, patch_embedding_list = [], []
                            extractor = PatchExtractor(
                                wsi_path=wsi_path,
                                patch_size=patch_size,
                                img_transforms=img_transforms,
                                force_patching_at_20x=self.force_patching_at_20x,
                                force_downsample=self.force_downsample,
                            )

                            # Before call batch_generate_patches(), we process PRISM, TITAN and gigapath_slide separately, because we gave img_transforms = None
                            if model_name == "prism":
                                self.process_prism(
                                    vision_encoder,
                                    text_encoder,
                                    tokenizer,
                                    report,
                                    patch_str,
                                    slide_id,
                                    self.device,
                                )
                                continue

                            elif model_name == "titan":
                                self.process_titan(
                                    vision_encoder,
                                    text_encoder,
                                    tokenizer,
                                    report,
                                    patch_size,
                                    patch_str,
                                    slide_id,
                                    self.device,
                                )
                                continue

                            elif model_name == "gigapath_slide":
                                self.process_gigapath_slide(
                                    patch_size, patch_str, slide_id, self.device
                                )
                                continue

                            elif vision_encoder is None:
                                break

                            for coords, patch in extractor.batch_generate_patches(
                                batch_size=self.patch_batch_size
                            ):
                                # Append coordinates of the patch
                                coords_list.append(coords)

                                patch_embedding = self.embed_img(
                                    vision_encoder, patch, self.device
                                )
                                patch_embedding_list.append(patch_embedding)

                            # Store coordinates, patch embeddings and report embeddings
                            # First, create np arrays by stacking the lists, sometimes we have observed that no patches are generated with CLAM
                            coords_list = np.concatenate(coords_list, axis=0)
                            patch_embedding_list = np.concatenate(
                                patch_embedding_list, axis=0
                            )
                        except Exception as e:
                            logging.error(
                                f"Error when patching /  building coords. Skipping: {e}"
                            )

                            # Add error
                            self.errors["slide_id"].append(slide_id)
                            self.errors["error"].append(f"{e}")
                            if self.error_counter is not None:
                                self.error_counter.inc(1)
                            continue

                        if self.save_patch_mean_pool_only:
                            patch_embedding_list = patch_embedding_list.mean(axis=0)

                        # Store coords and embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path, "coords", patch_str, slide_id
                            ),
                            arr=coords_list,
                        )

                        # Patch embeddings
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

                    # Delete models to free memory
                    del vision_encoder
                    del text_encoder

                    # Garbage collector and cache
                    gc.collect()
                    cuda_empty_cache()

                # Remove temporary WSI, the whole folder
                try:
                    shutil.rmtree(os.path.join(self.pipeline_temp_path, slide_uuid))
                except Exception as e:
                    logging.error(
                        f"Unexpected exception when removing temporary WSI {e}"
                    )
                wsi_count += 1

                # If we enabled observability, export 1 more WSI processed
                if self.tcga_counter is not None:
                    self.tcga_counter.set(wsi_count)

                # Also, log info
                logging.info(
                    f"WSI {slide_id} processed: ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                )
        return

    @torch.no_grad
    def _process_wsi_directories(self):
        """
        Processes the wsi_directories
        """

        for directory in self.wsi_directories:
            for model_name in tqdm(
                self.models_to_use,
                desc=f"Extracting embeddings from {directory}",
                total=len(self.models_to_use),
            ):
                # Load model
                vision_encoder, img_transforms, _, _ = model_utils.load_model(
                    model_name, self.device
                )
                logging.info(f"Current model {model_name}")

                # Set embedding function
                self.set_function_references(model_name)

                for idx, wsi_path in enumerate(
                    tqdm(
                        os.listdir(directory),
                        desc=f"Extracting embeddings from {directory}",
                        total=len(os.listdir(directory)),
                    )
                ):
                    # Generate patches and embed
                    for patch_size in self.patch_sizes:
                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)
                        slide_id = ".".join(wsi_path.split(".")[:-1])

                        # Check if file already exists to avoid overwriting
                        if os.path.exists(
                            os.path.join(
                                self.store_path,
                                "coords",
                                patch_str,
                                slide_id + ".npy",
                            )
                        ):
                            logging.info(
                                f"{wsi_path} exists at {self.store_path}/coords/{patch_str}, SKIPPING"
                            )
                            continue

                        try:
                            coords_list, patch_embedding_list = [], []
                            extractor = PatchExtractor(
                                wsi_path=os.path.join(directory, wsi_path),
                                patch_size=patch_size,
                                img_transforms=img_transforms,
                                force_patching_at_20x=self.force_patching_at_20x,
                                force_downsample=self.force_downsample,
                            )

                            if model_name == "prism":
                                self.process_prism(
                                    vision_encoder,
                                    None,
                                    None,
                                    None,
                                    patch_str,
                                    slide_id,
                                    self.device,
                                )
                                continue

                            elif model_name == "titan":
                                self.process_titan(
                                    vision_encoder,
                                    None,
                                    None,
                                    None,
                                    patch_size,
                                    patch_str,
                                    slide_id,
                                    self.device,
                                )
                                continue

                            elif model_name == "gigapath_slide":
                                self.process_gigapath_slide(
                                    patch_size,
                                    patch_str,
                                    slide_id,
                                    self.device,
                                )
                                continue

                            for coords, patch in extractor.batch_generate_patches(
                                batch_size=self.patch_batch_size
                            ):
                                # Append coordinates of the patch
                                coords_list.append(coords)

                                patch_embedding = self.embed_img(
                                    vision_encoder, patch, self.device
                                )
                                patch_embedding_list.append(patch_embedding)

                            # Store coordinates, patch embeddings and report embeddings
                            # First, create np arrays by stacking the lists
                            coords_list = np.concatenate(coords_list, axis=0)
                            patch_embedding_list = np.concatenate(
                                patch_embedding_list, axis=0
                            )
                        except Exception as e:
                            logging.error(
                                f"Error when patching / building coords. Skipping: {e}"
                            )

                            # Add error
                            self.errors["slide_id"].append(slide_id)
                            self.errors["error"].append(f"{e}")
                            if self.error_counter is not None:
                                self.error_counter.inc(1)

                            continue

                        # Store coords and embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "coords",
                                patch_str,
                                slide_id,
                            ),
                            arr=coords_list,
                        )

                        if self.save_patch_mean_pool_only:
                            patch_embedding_list = patch_embedding_list.mean(axis=0)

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

                    # Also, log info
                    logging.info(
                        f"WSI {wsi_path} processed for model {model_name}: ({idx + 1} / {len(os.listdir(directory))})"
                    )

                    # If the file was repaired, it was stored here, we remove it
                    if os.path.exists(os.path.join(self.pipeline_temp_path, wsi_path)):
                        os.remove(os.path.join(self.pipeline_temp_path, wsi_path))

                # Delete models to free memory
                del vision_encoder

                # Garbage collector and cache
                gc.collect()
                cuda_empty_cache()

                # If we enabled observability, export 1 more WSI processed
                if self.directory_wsi_counter is not None:
                    self.directory_wsi_counter.inc(1)

            # If we enabled observability, export 1 more directory processed
            if self.directory_counter is not None:
                self.directory_counter.inc(1)

        return

    def _process_report_dataframe(self):
        """
        Processes the report_dataframe
        """
        with torch.no_grad():
            for model_name in self.models_to_use:
                # Some models don't have text encoders, or simply, we don't want text embeddings from them
                if model_name in NO_TEXT_EMBEDDING:
                    if self.model_counter_report_df is not None:
                        self.model_counter_report_df.inc(1)
                    continue

                # Load model
                _, _, text_encoder, tokenizer = model_utils.load_model(
                    model_name, self.device
                )

                # Set embedding function
                self.set_function_references(model_name)

                for report_id, report in zip(
                    self.report_dataframe["report_id"].values,
                    self.report_dataframe["report"],
                ):
                    if model_name == "prism":
                        self.process_prism(
                            None,
                            text_encoder,
                            tokenizer,
                            report,
                            None,
                            report_id,
                            self.device,
                        )
                        continue

                    elif model_name == "titan":
                        self.process_titan(
                            None,
                            text_encoder,
                            tokenizer,
                            report,
                            None,
                            None,
                            report_id,
                            self.device,
                        )
                        continue

                    # Get report embedding and save it
                    report_embedding = self.embed_report(
                        model_name, text_encoder, tokenizer, report, self.device
                    )

                    if report_embedding is not None:
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "report_embeddings",
                                model_name,
                                report_id,
                            ),
                            arr=report_embedding,
                        )

                logging.info(f"All reports for model {model_name} processed")

                # Delete models to free memory
                del text_encoder

                # Garbage collector and cache
                gc.collect()
                cuda_empty_cache()

                # If we enabled observability, export 1 more model processed
                if self.model_counter_report_df is not None:
                    self.model_counter_report_df.inc(1)

        return

    def begin(self):
        """
        Launches the pipeline
        """

        # Create folders to store results
        self._create_store_paths()

        if self.tcga_wsi_report_dataframe is not None:
            if self.enable_observability:
                self.step.set(0)

            self._process_tcga()

        if self.wsi_directories is not None:
            if self.enable_observability:
                self.step.set(1)
                self.status.set(2)

            self._process_wsi_directories()

        if self.report_dataframe is not None:
            if self.enable_observability:
                self.step.set(2)
                self.status.set(2)

            self._process_report_dataframe()

        # Prometheus doesn't have time to scrape the pipeline finishing, we push to gateway
        if self.enable_observability:
            self.status.set(3)

            if self.push_gateway_url is not None and self.push_gateway_job is not None:
                push_to_gateway(
                    gateway=self.push_gateway_url,
                    job=self.push_gateway_job,
                    registry=self.registry,
                )

            # Close prometheus server
            self.prom_server.shutdown()
            self.prom_server.server_close()
            self.prom_thread.join()

        # Save errors
        if not self.errors:
            pd.DataFrame(data=self.errors).to_csv(
                os.path.join(self.store_path, "pipeline_errors.csv", index=False)
            )

        # Finally, remove temporary folder
        shutil.rmtree(self.pipeline_temp_path)

        return

import os
from tqdm_loggable.auto import tqdm
from typing import List

from collections.abc import Iterable
import shutil
import time
import logging
from requests.exceptions import HTTPError, ConnectionError, ConnectTimeout


from src.data.gdc import GDCWrapper
from src.data.load_data import load_wsi, prepare_csv

import src.models.models as model_utils
import src.models.forwards as model_forwards

from src.patching.patch_extractor import PatchExtractor
from config.config import (
    MODEL_DICT,
    NO_TEXT_EMBEDDING,
    NO_METADATA,
    MISSING_REPORT_VALUE,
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


# TODO: Add exception handling and check if paths exist
class Pipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        store_path: str,
        patch_sizes: Iterable[int],
        device: str,
        tcga_wsi_report_dataframe: str = None,
        wsi_directory: str = None,
        report_dataframe: str = None,
        batch_size: int = 32,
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
        :param store_path: Path to store the embeddings (recommended absolute path). If path doesn't exist, it will create it
        :param patch_sizes: Iterable of ints representing the patch_size.
        :param device: Device.
        :param tcga_wsi_report_dataframe: Path to a DataFrame containing two columns: 1.- 'slide_id' which are TCGA slide ids, 2.- 'report' the associated report of the slide.
        the columns must necessarily exist, and the rest will not be used.
        :param wsi_directory: Directory where raw WSIs are stored.
        :param report_dataframe: Path to a DataFrame containing two columns: 1.- 'report_id' which is the ID of the report, the Embedder will use the ID to store the embedding, so make
        sure they are unique. 2.- 'report' The raw report text sequence. The columns must necessarily exist, and the rest will not be used.
        :param batch_size: Batch size.
        :param enable_observability: Whether enable observability tools (Grafana).

        :type models_to_use: Iterable[str]
        :type store_path: str | pathlib.PosixPath
        :type patch_sizes: Iterable[int]
        :type device: str
        :type tcga_wsi_report_dataframe: str
        :type wsi_directory: str | pathlib.PosixPath
        :type report_dataframe: str
        :type batch_size: int
        :type enable_observability: bool
        """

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
        self.batch_size = batch_size
        self.device = device

        # Arguments for Patch Extractor
        self.area_threshold = kwargs.get("area_threshold", 100)
        self.hole_area_threshold = kwargs.get("hole_area_threshold", 16)
        self.max_holes = kwargs.get("max_holes", 8)
        self.white_threshold = kwargs.get("white_threshold", 15)
        self.black_threshold = kwargs.get("black_threshold", 50)

        # Arguments for GDCWrapper
        self.max_retries = kwargs.get("max_retries", 5)

        # TODO: Enable TLS (certfile... etc)
        self.enable_observability = enable_observability
        if self.enable_observability:
            self.registry = CollectorRegistry()

            self.tcga_counter = Counter(
                name="tcga_counter",
                documentation="The number of TCGA WSI processed so far",
                registry=self.registry,
            )

            self.model_wsi_counter = Counter(
                name="model_wsi_counter",
                documentation="The number of models that have processed all WSIs at wsi_directory",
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
                documentation="Pipeline step (0 - TCGA, 1 - wsi_directory, 2 - report dataframe)",
                registry=self.registry,
            )

            self.status = Gauge(
                name="pipeline_status",
                documentation="Pipeline status (0 - Building, 1 - Download, 2 - Processing, 3 - Finished)",
                registry=self.registry,
            )

            self.push_gateway_url = kwargs.get("push_gateway_url")
            self.push_gateway_job = kwargs.get("push_gateway_job")
            start_http_server(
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
            self.model_wsi_counter = None
            self.model_counter_report_df = None
            self.error_counter = None
            self.status = None
            self.push_gateway_url = None
            self.push_gateway_job = None
            self.info = None

        return

    def attempt_download(self, slide_id) -> bool:
        """
        Attempts to download a WSI from GDC

        :param slide_id: The slide id
        :type slide_id: str

        :returns: True if the download is correct, False otherwise
        """
        # Attempt to download WSI in a temporary storage. Since there can be errors when downloading
        # we have max_retries parameters
        for retry in range(1, self.max_retries + 1):
            # Attempt download
            try:
                correct_download = GDCWrapper.download_wsi(
                    slide_id=slide_id,
                    dir_path=os.path.join(self.store_path, "temp"),
                    filename=slide_id,
                    check_md5_at_end=True,
                )

                # File downloaded, but wrong MD5
                if not correct_download:
                    logging.error(
                        f"Incorrect MD5 checksum of {slide_id}, retrying ({retry} / {self.max_retries + 1})"
                    )
                    continue

                logging.info(f"Correct MD5 Checksum for {slide_id}")
                return True

            # We catch any error, but don't stop pipeline
            except ValueError as ve:
                logging.error(
                    f"Empty hit list when downloading WSI {slide_id}, skipping - Details: {ve}"
                )

                # Stop retrying
                return False

            except (HTTPError, ConnectionError, ConnectTimeout) as error:
                logging.exception(
                    f"Network Exception when downloading WSI {slide_id} ({retry} / {self.max_retries + 1}) - Details: {error}"
                )

                # If observability is on, increment error counter
                if self.error_counter is not None:
                    self.error_counter.inc(1)

                # Before re attempting the download, we wait some time
                time.sleep(30 * retry)
                continue

            except Exception as e:
                logging.exception(
                    f"Unexpected Exception when downloading WSI {slide_id} ({retry} / {self.max_retries + 1}) - Details: {e}"
                )

                # If observability is on, increment error counter
                if self.error_counter is not None:
                    self.error_counter.inc(1)

                # Before re attempting the download, we wait some time
                time.sleep(30 * retry)

                # TODO: Prometheus Export status = 'sleeping'
                continue

        # Max retries reached and didn't download, skip it
        return False

    def _create_store_paths(self) -> None:
        """
        Creates store paths for coords, patch embeddings and report_embeddings
        """

        # Patch embeddings and coords
        for patch_size in self.patch_sizes:
            # e.g. 256x256
            patch_str = str(patch_size) + "x" + str(patch_size)

            os.makedirs(
                os.path.join(self.store_path, "coords", patch_str), exist_ok=True
            )

            for model in [
                "virchow",
                "conch",
                "keep",
                "musk",
                "gigapath_patch",
                "histgen_dino",
            ]:
                os.makedirs(
                    os.path.join(self.store_path, "patch_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # Make folders for TITAN, PRISM and Gigapath separately
            for model in ["titan", "gigapath_slide"]:
                os.makedirs(
                    os.path.join(self.store_path, "slide_embeddings", model, patch_str),
                    exist_ok=True,
                )

            # For PRISM, we save two things, the embeddings and the latents
            os.makedirs(
                os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    "slide_embedding",
                    patch_str,
                ),
                exist_ok=True,
            )
            os.makedirs(
                os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    "slide_latents",
                    patch_str,
                ),
                exist_ok=True,
            )

            # Special case: We test if different patch size affect Prism's text report
            os.makedirs(
                os.path.join(self.store_path, "report_embeddings", "prism", patch_str),
                exist_ok=True,
            )

        # Report (text) embeddings, PRISM is a special case handled before
        for model in ["titan", "keep", "musk"]:
            os.makedirs(
                os.path.join(self.store_path, "report_embeddings", model),
                exist_ok=True,
            )

        # Temporary directory
        os.makedirs(
            os.path.join(self.store_path, "temp"),
            exist_ok=True,
        )

        return

    def embed_img(self, vision_encoder, patch: torch.Tensor, device: str):

        return self.img_embedding_function(
            vision_encoder=vision_encoder, patch=patch, device=device
        )

    def embed_report(
        self, model_name: str, text_encoder, tokenizer, text: str, device: str
    ):

        if model_name == "titan" or model_name == "prism":
            # We process them separately
            return None

        # Tokenize
        tokenized_text = self.tokenizing_function(text, tokenizer, device)

        # Get text report
        return self.report_embedding_function(
            text_encoder,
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

        elif model_name == "conch":
            self.img_embedding_function = model_forwards.get_patch_embeddings
            self.tokenizing_function = (
                self.dummy_return_none
            )  # CONCH doesn't have tokenizer
            self.report_embedding_function = (
                self.dummy_return_none
            )  # CONCH doesn't have text encoder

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
        patch_str: List[str],
        slide_id: str,
        device: str,
    ):
        """
        Processes the embeddings for PRISM.
        WARNING: Prism requires the virchow2 patch latents to compute a text embedding.

        If you don't have patch embeddings and you only have a report, you can't use this function.
        If you are using this function then slide_id must match the path:
        ...store_path/slide_embeddings/prism/slide_latents/slide_id
        To correct take the slide latents that match the report
        """

        if vision_encoder is not None:
            # Load patch embeddings
            patch_embeddings = torch_from_numpy(
                np.load(
                    os.path.join(  # PRISM needs Virchow2 embeddings
                        self.store_path,
                        "patch_embeddings",
                        "virchow",
                        patch_str[0],
                        slide_id + ".npy",
                    )
                )
            )

            # Get slide embedding
            slide_embedding, slide_latents = self.img_embedding_function(
                vision_encoder, device, patch_embeddings
            )

            # Save both
            np.save(
                file=os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    "slide_embedding",
                    patch_str[0],
                    slide_id,
                ),
                arr=slide_embedding,
            )

            np.save(
                file=os.path.join(
                    self.store_path,
                    "slide_embeddings",
                    "prism",
                    "slide_latents",
                    patch_str[0],
                    slide_id,
                ),
                arr=slide_latents,
            )

            # Add to metadata
            self.metadata["prism"].append(slide_embedding.shape)

        if text_encoder is not None:
            # Loop over the patch_str
            for p_str in patch_str:
                slide_latents = torch_from_numpy(
                    np.load(
                        file=os.path.join(
                            self.store_path,
                            "slide_embeddings",
                            "prism",
                            "slide_latents",
                            p_str,
                            slide_id + ".npy",
                        )
                    )
                )

                # Tokenize
                tokenized_text = self.tokenizing_function(report, tokenizer, device)

                # Get report embedding, it's kind of a special case from PRISM, where we manually set kwargs
                report_embedding = self.report_embedding_function(
                    text_encoder,
                    input_ids=tokenized_text["input_ids"],
                    patch_latents=slide_latents.to(device),
                )

                # Save report
                np.save(
                    file=os.path.join(
                        self.store_path,
                        "report_embeddings",
                        "prism",
                        p_str,
                        slide_id,
                    ),
                    arr=report_embedding,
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
                        "conch",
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

            # Add to metadata
            self.metadata["titan"].append(slide_embedding.shape)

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

        # Add to metadata
        self.metadata["gigapath_slide"].append(slide_embedding.shape)

        return

    def _process_tcga(self) -> None:
        """
        Processes the tcga_wsi_report_dataframe
        """
        # Disable gradients
        with torch.no_grad():
            for idx, (slide_id, report) in enumerate(
                zip(
                    self.tcga_wsi_report_dataframe["slide_id"].values,
                    self.tcga_wsi_report_dataframe["report"].values,
                )
            ):
                # Attempt download
                if self.enable_observability:
                    self.status.set(1)
                continue_loop = self.attempt_download(slide_id)

                if not continue_loop:
                    logging.error(f"Skipping WSI {slide_id}")
                    continue

                # Load WSI if everything went well, here there is not a try except, because we directly downloaded it and checked md5.
                # There shouldn't be any errors...
                try:
                    wsi = load_wsi(
                        path=os.path.join(self.store_path, "temp", slide_id + ".svs"),
                    )

                # But just in case
                except Exception as e:
                    logging.exception(
                        f"Unexpected exception when loading WSI {slide_id} - Details: {e}"
                    )
                    continue

                if self.enable_observability:
                    self.status.set(2)

                # Add slide to index of metadata
                self.metadata_index.append(slide_id)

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
                                    slide_id + "_report",
                                ),
                                arr=report_embedding,
                            )

                    # Generate patches and embed
                    for patch_size in tqdm(
                        self.patch_sizes, desc="Extracting embeddings..."
                    ):
                        coords_list, patch_embedding_list = [], []
                        extractor = PatchExtractor(
                            wsi=wsi,
                            patch_size=patch_size,
                            img_transforms=img_transforms,
                            area_threshold=self.area_threshold,
                            hole_area_threshold=self.hole_area_threshold,
                            max_holes=self.max_holes,
                            white_threshold=self.white_threshold,
                            black_threshold=self.black_threshold,
                        )

                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)
                        logging.info(
                            f"Index: {idx + 1}, current model {model_name}, patch_size {patch_str}"
                        )

                        # Before call batch_generate_patches(), we process PRISM, TITAN and gigapath_slide separately, because we gave img_transforms = None
                        if model_name == "prism":
                            self.process_prism(
                                vision_encoder,
                                text_encoder,
                                tokenizer,
                                report,
                                [patch_str],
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
                            batch_size=self.batch_size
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

                        # Store coords and embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path, "coords", patch_str, slide_id
                            ),
                            arr=coords_list,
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

                        # Add to metadata
                        self.metadata[model_name].append(patch_embedding_list.shape)

                    # Delete models to free memory
                    del vision_encoder
                    del text_encoder

                    # Garbage collector and cache
                    gc.collect()
                    cuda_empty_cache()

                # Remove temporary WSI
                os.remove(path=os.path.join(self.store_path, "temp", slide_id + ".svs"))

                # If we enabled observability, export 1 more WSI processed
                if self.tcga_counter is not None:
                    self.tcga_counter.inc(1)

                # Also, log info
                logging.info(
                    f"WSI {slide_id} processed: ({idx + 1} / {len(self.tcga_wsi_report_dataframe)})"
                )
        return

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
                # Load model
                vision_encoder, img_transforms, _, _ = model_utils.load_model(
                    model_name, self.device
                )
                logging.info(f"Current model {model_name}")

                # Set embedding function
                self.set_function_references(model_name)

                for idx, wsi_path in enumerate(
                    tqdm(
                        os.listdir(self.wsi_directory),
                        desc="Extracting embeddings from WSI directory...",
                    )
                ):
                    # Try to load
                    try:
                        wsi = load_wsi(
                            path=os.path.join(self.wsi_directory, wsi_path),
                            repair_store_path=os.path.join(
                                self.store_path, "temp", wsi_path
                            ),
                        )

                    # In case of error, do not stop pipeline, just skip it
                    except Exception as e:
                        logging.exception(
                            f"Unexpected exception when loading WSI {wsi_path} - Details: {e}"
                        )

                        # If observability is on, increment error counter, also, don't count the same error twice, just on the first model
                        if self.error_counter is not None and model_index == 0:
                            self.error_counter.inc(1)

                        continue

                    # Generate patches and embed
                    for patch_size in self.patch_sizes:
                        coords_list, patch_embedding_list = [], []
                        extractor = PatchExtractor(
                            wsi=wsi,
                            patch_size=patch_size,
                            img_transforms=img_transforms,
                            area_threshold=self.area_threshold,
                            hole_area_threshold=self.hole_area_threshold,
                            max_holes=self.max_holes,
                            white_threshold=self.white_threshold,
                            black_threshold=self.black_threshold,
                        )

                        # e.g. 256x256
                        patch_str = str(patch_size) + "x" + str(patch_size)
                        logging.info(
                            f"Index: {idx + 1}, current model {model_name}, patch_size {patch_str}"
                        )

                        if model_name == "prism":
                            self.process_prism(
                                vision_encoder,
                                None,
                                None,
                                None,
                                [patch_str],
                                ".".join(wsi_path.split(".")[:-1]),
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
                                ".".join(wsi_path.split(".")[:-1]),
                                self.device,
                            )
                            continue

                        elif model_name == "gigapath_slide":
                            self.process_gigapath_slide(
                                patch_size,
                                patch_str,
                                ".".join(wsi_path.split(".")[:-1]),
                                self.device,
                            )
                            continue

                        for coords, patch in extractor.batch_generate_patches(
                            batch_size=self.batch_size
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

                        # Store coords and embeddings
                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "coords",
                                patch_str,
                                ".".join(wsi_path.split(".")[:-1]),
                            ),
                            arr=coords_list,
                        )

                        np.save(
                            file=os.path.join(
                                self.store_path,
                                "patch_embeddings",
                                model_name,
                                patch_str,
                                ".".join(wsi_path.split(".")[:-1]),
                            ),
                            arr=patch_embedding_list,
                        )

                        # Add to metadata
                        self.metadata[model_name].append(patch_embedding_list.shape)

                    # Also, log info
                    logging.info(
                        f"WSI {wsi_path} processed for model {model_name}: ({idx + 1} / {len(os.listdir(self.wsi_directory))})"
                    )

                    # If the file was repaired, it was stored here, we remove it
                    if os.path.exists(os.path.join(self.store_path, "temp", wsi_path)):
                        os.remove(os.path.join(self.store_path, "temp", wsi_path))

                # Delete models to free memory
                del vision_encoder

                # Garbage collector and cache
                gc.collect()
                cuda_empty_cache()

                # If we enabled observability, export 1 more WSI processed
                if self.model_wsi_counter is not None:
                    self.model_wsi_counter.inc(1)

        # Add slides to metadata
        self.metadata_index.extend(os.listdir(self.wsi_directory))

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
                            [
                                f"{patch_size}x{patch_size}"
                                for patch_size in self.patch_sizes
                            ],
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

        # TODO: Improve Metadata gathering
        self.metadata = {
            model: [] for model in self.models_to_use if model not in NO_METADATA
        }
        self.metadata_index = []

        if self.tcga_wsi_report_dataframe is not None:
            if self.enable_observability:
                self.step.set(0)

            self._process_tcga()

        if self.wsi_directory is not None:
            if self.enable_observability:
                self.step.set(1)
                self.status.set(2)

            self._process_wsi_directory()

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

        # Write metadata
        pd.DataFrame(data=self.metadata, index=self.metadata_index).to_csv(
            os.path.join(self.store_path, "metadata.csv")
        )

        # Finally, remove temporary folder
        shutil.rmtree(os.path.join(self.store_path, "temp"))

        return

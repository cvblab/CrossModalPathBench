import os
import shutil
from tqdm_loggable.auto import tqdm
from typing import Optional

from collections.abc import Iterable
import logging

from src.data.gdc import GDCWrapper
import src.models.generate as generate_utils
from src.patching.patch_extractor import PatchExtractor
import src.models.models as model_utils
from src.data.load_data import prepare_csv

from config.config import GEN_MODELS, WSI_LLAVA_PROMPT


import torch
from torch import from_numpy as torch_from_numpy
from torchvision.transforms import ToPILImage
import numpy as np
import pandas as pd
import openslide

# Clean memory
import gc
from torch.cuda import empty_cache as cuda_empty_cache

from prometheus_client import (
    start_http_server,
    Counter,
    CollectorRegistry,
    ProcessCollector,
    Gauge,
)


class GenPipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        pipeline_store_path: str,
        device: str,
        embeddings_folder: Optional[str],
        tcga_wsi_report_dataframe: Optional[str],
        wsi_directories: Optional[Iterable[str]],
        enable_observability: Optional[bool],
        **kwargs,
    ):
        """
        Constructor of class GenPipeline, which implements automatic generation of reports with certain models. It creates a DataFrame containing the reports.

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to generate report.
        :param pipeline_store_path: Path to store the dataframe containing report
        :param embeddings_folder: Path where the pre-extracted embeddings are stored, this is assumed to be a folder which consists of subfolders with embeddings for each models
        (e.g embeddings_folder/wsi_llava/... is the path where the embeddings for WSI-LLaVa are stored. embeddings_folder/histgen/... for HistGen and so on).
        :param tcga_wsi_report_dataframe: Path to a DataFrame containing two columns: 1.- 'slide_id' which are TCGA slide ids, 2.- 'report' the associated report of the slide.
        the columns must necessarily exist, and the rest will not be used.
        :param wsi_directories: List of directories where raw WSIs are stored.
        :param enable_observability: Whether enable observability tools (Prometheus).
        :param device: Device.

        :type models_to_use: Iterable[str]
        :type store_path: str | pathlib.PosixPath
        :type device: str
        :type embeddings_folder: str
        :type tcga_wsi_report_dataframe: str
        :type wsi_directories: Iterable[str | pathlib.PosixPath]
        :type enable_observability: bool
        """
        self.models_to_use = models_to_use
        self.store_path = pipeline_store_path
        self.embeddings_folder = embeddings_folder
        self.wsi_directories = wsi_directories
        self.report_dataframe_dict = {model: [] for model in self.models_to_use}
        self.report_dataframe_dict["slide_id"] = []
        self.device = device

        self.tcga_wsi_report_dataframe = (
            prepare_csv(tcga_wsi_report_dataframe)
            if tcga_wsi_report_dataframe is not None
            else None
        )
        self.slide_batch_size = kwargs.get("slide_batch_size", 8)
        self.max_workers = kwargs.get("max_workers", 2)
        self.max_retries = kwargs.get("max_retries", 10)

        self.model_kwargs = {
            "histgen": {},
            # WSI_LLaVa kwargs
            "wsi_llava": {
                "prompt_text": kwargs.get("wsi_llava_prompt", WSI_LLAVA_PROMPT),
                "max_new_tokens": kwargs.get("wsi_llava_max_new_tokens", 1024),
                "temperature": kwargs.get("wsi_llava_temperature", 0.1),
            },
        }

        self.enable_observability = enable_observability
        if self.enable_observability:
            self.registry = CollectorRegistry()

            self.medgemma_tcga_counter = Gauge(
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

            self.reports_generated = Counter(
                name="reports_generated",
                documentation="The number of reports generated",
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
                port=kwargs.get("exporter_port"),
                addr=kwargs.get("bind_address"),
                registry=self.registry,
            )
            logging.info(f"Metrics server started on {kwargs.get('exporter_port')}")
            ProcessCollector(registry=self.registry)
            self.status.set(0)

        else:
            self.registry = None
            self.medgemma_tcga_counter = None
            self.medgemma_directory_counter = None
            self.medgemma_directory_wsi_counter = None
            self.reports_generated = None
            self.status = None
            self.push_gateway_url = None
            self.push_gateway_job = None

        # Create store path
        os.makedirs(self.store_path, exist_ok=True)
        os.makedirs(os.path.join(self.store_path, "temp"), exist_ok=True)
        return

    @staticmethod
    def dummy_return_none(*args, **kwargs):
        return None

    def set_function_reference(self, model_name: str):

        if model_name == "histgen":
            self.generate_function = generate_utils.generate_histgen_report
        elif model_name == "wsi_llava":
            self.generate_function = generate_utils.generate_wsi_llava_report
        elif model_name == "medgemma":
            self.generate_function = generate_utils.generate_medgemma_report
        else:
            raise NotImplementedError(
                f"Generate function for {model_name} not yet implemented, available are {GEN_MODELS}"
            )

        return

    def _process_medgemma_from_tcga(self) -> None:
        """
        Generates reports from MedGemma downloading images from TCGA
        """

        def batch_tcga_df(tcga_df, batch_size):
            """Helper function that returns batch of the tcga dataframe"""
            all_slide_ids = list(tcga_df["slide_id"].values)
            for i in range(0, len(tcga_df), batch_size):
                yield all_slide_ids[i : i + batch_size]

        # Helper transform
        to_pil = ToPILImage()

        # Load model
        _, _, model, tokenizer = model_utils.load_model(
            model_name="medgemma", device=self.device
        )

        # Set gen function
        self.set_function_reference("medgemma")

        # Loop variables
        slide_ids_list, report_list = [], []
        wsi_count = 0
        # Get batches of slide ids and reports
        for slide_ids in batch_tcga_df(
            self.tcga_wsi_report_dataframe, batch_size=self.slide_batch_size
        ):
            # Attempt download
            if self.enable_observability:
                self.status.set(1)

            # Download batch of slides
            slide_uuids, error = GDCWrapper.parallel_download(
                slide_ids=slide_ids,
                dir_path=os.path.join(self.store_path, "temp"),
                max_workers=self.max_workers,
                retries=self.max_retries,
            )

            if self.error_counter is not None and error:
                self.error_counter.inc(1)

            if self.enable_observability:
                self.status.set(2)

            # GDC-Client makes a directory with the name of the uuid and stores the .svs inside
            for slide_id, slide_uuid in zip(slide_ids, slide_uuids):
                # Some slide uuids might be None (no file available)
                if slide_uuid is None:
                    wsi_count += 1
                    logging.info(
                        f"Skipping {slide_id} - file unavailable ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                    )
                    continue

                wsi_path = os.path.join(
                    self.store_path, "temp", slide_uuid, slide_id + ".svs"
                )

                if not os.path.exists(wsi_path):
                    logging.error(f"Unexpected path {wsi_path}, skipping")
                    continue

                # Extract patches
                pe = PatchExtractor(wsi_path=wsi_path, patch_size=1024)
                # In the official example they extract patches at 10x
                if (
                    int(
                        pe.wsi.getOpenSlide().properties.get(
                            openslide.PROPERTY_NAME_OBJECTIVE_POWER, -1
                        )
                    )
                    == 40
                ):
                    pe.patch_params["custom_downsample"] = 4
                elif (
                    int(
                        pe.wsi.getOpenSlide().properties.get(
                            openslide.PROPERTY_NAME_OBJECTIVE_POWER, -1
                        )
                    )
                    == 20
                ):
                    pe.patch_params["custom_downsample"] = 2

                # Get all patches
                patches_list = []
                for _, patch in pe._patch_generator():
                    patches_list.append(to_pil(patch.squeeze(0)))

                # Generate report
                report = self.generate_function(
                    model,
                    tokenizer,
                    patches_list,
                    self.device,
                )

                # Clear memory
                gc.collect()
                torch.cuda.empty_cache()

                # Update variables
                slide_ids_list.append(slide_id)
                report_list.append(report)
                wsi_count += 1

                # Write every report
                pd.DataFrame(
                    data={"slide_id": slide_ids_list, "medgemma": report_list}
                ).to_csv(
                    os.path.join(self.store_path, "tcga_medgemma_reports.csv"),
                    index=False,
                )

                # Log one report done
                logging.info(
                    f"WSI {slide_id} processed: ({wsi_count} / {len(self.tcga_wsi_report_dataframe)})"
                )

                # Remove temporary WSI, the whole folder
                try:
                    shutil.rmtree(os.path.join(self.store_path, "temp", slide_uuid))
                except Exception as e:
                    logging.error(
                        f"Unexpected exception when removing temporary WSI {e}"
                    )

                if self.enable_observability:
                    self.medgemma_tcga_counter.set(wsi_count)

        return

    # Medgemma is a special case
    def _process_medgemma_from_wsi_directory(self) -> None:
        # Disable gradients
        with torch.no_grad():
            # Helper transform
            to_pil = ToPILImage()

            # Load model
            _, _, model, tokenizer = model_utils.load_model(
                model_name="medgemma", device=self.device
            )

            # Set gen function
            self.set_function_reference(model_name="medgemma")

            # Try to load checkpoint
            try:
                already_computed = pd.read_csv(
                    os.path.join(self.store_path, "medgemma_reports.csv")
                )["slide_id"].to_list()
            except Exception:
                logging.info("Report csv not found. Beginning generation")
                already_computed = []

            for directory in self.wsi_directories:
                # Loop variables
                slide_ids_list, report_list = [], []
                wsi_count = 0

                # Filter WSIs that have already been computed
                wsis_to_compute = [
                    wsi_path
                    for wsi_path in os.listdir(directory)
                    if wsi_path not in already_computed
                ]
                for wsi_path in tqdm(
                    wsis_to_compute,
                    total=len(wsis_to_compute),
                    desc="Generating reports with medgemma",
                ):
                    # Patching
                    pe = PatchExtractor(
                        wsi_path=os.path.join(directory, wsi_path), patch_size=1024
                    )
                    # In the official example they extract patches at 10x
                    if (
                        int(
                            pe.wsi.getOpenSlide().properties.get(
                                openslide.PROPERTY_NAME_OBJECTIVE_POWER, -1
                            )
                        )
                        == 40
                    ):
                        pe.patch_params["custom_downsample"] = 4
                    elif (
                        int(
                            pe.wsi.getOpenSlide().properties.get(
                                openslide.PROPERTY_NAME_OBJECTIVE_POWER, -1
                            )
                        )
                        == 20
                    ):
                        pe.patch_params["custom_downsample"] = 2

                    # Get all patches
                    patches_list = []
                    for _, patch in pe._patch_generator():
                        patches_list.append(to_pil(patch.squeeze(0)))

                    # Generate report
                    report = self.generate_function(
                        model,
                        tokenizer,
                        patches_list,
                        self.device,
                    )

                    # Clear memory
                    gc.collect()
                    torch.cuda.empty_cache()

                    # Update variables
                    slide_ids_list.append(wsi_path)
                    report_list.append(report)
                    wsi_count += 1

                    # Write CSV
                    pd.DataFrame(
                        data={"slide_id": slide_ids_list, "medgemma": report_list}
                    ).to_csv(
                        os.path.join(
                            self.store_path, "wsi_directory_medgemma_reports.csv"
                        ),
                        index=False,
                    )

                    # Log one report done
                    logging.info(
                        f"WSI {wsi_path} processed: ({wsi_count} / {len(os.listdir(directory))})"
                    )

                    if self.enable_observability:
                        self.directory_wsi_counter.inc(1)

                if self.enable_observability:
                    self.directory_counter.inc(1)
        return

    def _generate_reports(self) -> None:
        """
        Generates the reports and build the report dataframe
        """
        # Disable gradients
        with torch.no_grad():
            # Iterate over folder (embeddings_folder should be an absolute path)
            for folder in os.listdir(self.embeddings_folder):
                # Folder should match the models
                if folder not in GEN_MODELS:
                    logging.warning(
                        f"folder: '{os.path.join(self.embeddings_folder, folder)}' is not one of the implemented models: '{GEN_MODELS}', please check if the name matches the models"
                    )
                    continue

                # Load model (folder should match the model name e.g. folder == "wsi_llava")
                _, _, model, tokenizer = model_utils.load_model(
                    model_name=folder, device=self.device
                )
                self.set_function_reference(model_name=folder)
                logging.info(f"Loaded model {folder}")

                # Loop variables
                slide_ids_list, report_list = [], []

                # Iterate over embeddings
                for embedding_path in tqdm(
                    os.listdir(os.path.join(self.embeddings_folder, folder)),
                    desc=f"Generating reports for model: {folder}",
                    total=len(os.listdir(os.path.join(self.embeddings_folder, folder))),
                ):
                    # Load embedding
                    embedding = torch_from_numpy(
                        np.load(
                            os.path.join(self.embeddings_folder, folder, embedding_path)
                        )
                    )

                    # Generate report
                    report = self.generate_function(
                        model,
                        tokenizer,
                        embedding,
                        self.device,
                        **self.model_kwargs[folder],
                    )

                    slide_ids_list.append(embedding_path.split("/")[-1])
                    report_list.append(report)

                    pd.DataFrame(
                        data={"slide_id": slide_ids_list, folder: report_list}
                    ).to_csv(os.path.join(self.store_path, f"{folder}_reports.csv"))

                    if self.enable_observability:
                        self.reports_generated.inc(1)

                # Free memory
                del model, tokenizer
                gc.collect()
                cuda_empty_cache()

        return

    def begin(self):
        """
        Launches the pipeline
        """

        if "medgemma" in self.models_to_use:
            if self.tcga_wsi_report_dataframe is not None:
                self._process_medgemma_from_tcga()

            if self.wsi_directories is not None:
                if self.enable_observability:
                    self.status.set(2)

                self._process_medgemma_from_wsi_directory()

        # Generate reports
        if self.embeddings_folder is not None:
            if self.enable_observability:
                self.status.set(2)

            self._generate_reports()
            logging.info("Generation finished")

        return

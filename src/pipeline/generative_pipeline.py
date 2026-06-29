import os
import shutil
from tqdm_loggable.auto import tqdm
from typing import Optional

import logging

from src.data.gdc import GDCWrapper

import src.models.generate as generate_utils
from src.patching.patch_extractor import PatchExtractor

import src.models.models as model_utils
from src.pipeline.pipeline import Pipeline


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
    Counter,
)


class GenPipeline(Pipeline):
    def __init__(
        self,
        embeddings_folder: Optional[str],
        **kwargs,
    ):
        """
        Constructor of class GenPipeline, which implements automatic generation of reports with certain models. It creates a DataFrame containing the reports.

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to generate report.
        :param pipeline_store_path: Path to store the dataframe containing report
        :param embeddings_folder: Path where the pre-extracted embeddings are stored, this is assumed to be a folder which consists of subfolders with embeddings for each models
        (e.g embeddings_folder/wsi_llava/... is the path where the embeddings for WSI-LLaVa are stored. embeddings_folder/histgen/... for HistGen and so on).

        :type models_to_use: Iterable[str]
        :type embeddings_folder: str
        """
        self.embeddings_folder = embeddings_folder
        super().__init__(**kwargs)

        self.report_dataframe_dict = {model: [] for model in self.models_to_use}
        self.report_dataframe_dict["slide_id"] = []

        self.model_kwargs = {
            "histgen": {},
            # WSI_LLaVa kwargs
            "wsi_llava": {
                "prompt_text": kwargs.get("wsi_llava_prompt", WSI_LLAVA_PROMPT),
                "max_new_tokens": kwargs.get("wsi_llava_max_new_tokens", 1024),
                "temperature": kwargs.get("wsi_llava_temperature", 0.1),
            },
        }

        if self.enable_observability:
            self.reports_generated = Counter(
                name="reports_generated",
                documentation="The number of reports generated",
                registry=self.registry,
            )
        else:
            self.reports_generated = None

        # Create store path
        os.makedirs(self.store_path, exist_ok=True)

        # Temporary directory for TCGA slides
        os.makedirs(
            os.path.join(self.pipeline_temp_path),
            exist_ok=True,
        )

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
                dir_path=self.pipeline_temp_path,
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
                    self.pipeline_temp_path, slide_uuid, slide_id + ".svs"
                )

                if not os.path.exists(wsi_path):
                    logging.error(f"Unexpected path {wsi_path}, skipping")
                    continue

                try:
                    # Extract patches
                    pe = PatchExtractor(
                        wsi_path=wsi_path,
                        patch_size=1024,
                        force_downsample=self.force_downsample,
                    )

                    # In the official example they extract patches at 10x, even if we force it, here we make sure it's a correct one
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
                except Exception as e:
                    logging.error(f"Error when patching or generating, SKIPPING {e}")

                    # Clear memory
                    gc.collect()
                    torch.cuda.empty_cache()

                    continue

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
                    shutil.rmtree(os.path.join(self.pipeline_temp_path, slide_uuid))
                except Exception as e:
                    logging.error(
                        f"Unexpected exception when removing temporary WSI {e}"
                    )

                if self.enable_observability:
                    self.tcga_counter.set(wsi_count)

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
                    try:
                        # Patching, MedGemma is supposed to patch at 896x896, but we keep it at 1024
                        pe = PatchExtractor(
                            wsi_path=os.path.join(directory, wsi_path),
                            patch_size=1024,
                            force_downsample=self.force_downsample,
                        )
                        # In the official example they extract patches at 10x, even if we force it, here we make sure it's a correct one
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
                    except Exception as e:
                        logging.error(
                            f"Error when patching or generating, SKIPPING {e}"
                        )

                        # Clear memory
                        gc.collect()
                        torch.cuda.empty_cache()

                        continue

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
                            self.store_path, "wsi_directories_medgemma_reports.csv"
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

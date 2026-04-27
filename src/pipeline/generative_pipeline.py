import os
from tqdm_loggable.auto import tqdm
from pathlib import Path

from collections.abc import Iterable
import logging


import src.models.generate as generate_utils
from src.patching.patch_extractor import PatchExtractor
import src.models.models as model_utils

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


class GenPipeline:
    def __init__(
        self,
        models_to_use: Iterable[str],
        pipeline_store_path: str,
        embeddings_folder: str,
        device: str,
        **kwargs,
    ):
        """
        Constructor of class GenPipeline, which implements automatic generation of reports with certain models. It creates a DataFrame containing the reports.

        Kwargs:
        - wsi_llava_prompt: Prompt for WSI-LLaVa
        - wsi_llava_max_new_tokens: Maximum new tokens for WSI-LLaVa to generate (default 512)
        - wsi_llava_temperature: Temperature for WSI-LLaVa (default 0.1)

        :param models_to_use: Iterable containing strings, which are the names of the models which we will use to generate report.
        :param store_path: Path to store the dataframe containing report
        :param embeddings_folder: Path where the pre-extracted embeddings are stored, this is assumed to be a folder which consists of subfolders with embeddings for each models
        (e.g embeddings_folder/wsi_llava/... is the path where the embeddings for WSI-LLaVa are stored. embeddings_folder/histgen/... for HistGen and so on).
        :param device: Device.

        :type models_to_use: Iterable[str]
        :type store_path: str | pathlib.PosixPath
        :type device: str
        :type enable_observability: bool
        """
        self.models_to_use = models_to_use
        self.store_path = pipeline_store_path
        self.embeddings_folder = embeddings_folder
        self.wsi_folder = kwargs.get("wsi_folder")
        self.report_dataframe_dict = {model: [] for model in self.models_to_use}
        self.report_dataframe_index_dict = {model: [] for model in self.models_to_use}
        self.device = device

        self.model_kwargs = {
            "histgen": {},
            # WSI_LLaVa kwargs
            "wsi_llava": {
                "prompt_text": kwargs.get("wsi_llava_prompt", WSI_LLAVA_PROMPT),
                "max_new_tokens": kwargs.get("wsi_llava_max_new_tokens", 512),
                "temperature": kwargs.get("wsi_llava_temperature", 0.1),
            },
        }

        if not Path(self.store_path).is_absolute():
            logging.warning(
                "WARNING: store_path should be an absolute path to avoid confusion, currently it is not absolute."
            )

        # Create store path
        os.makedirs(self.store_path, exist_ok=True)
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

    def _process_medgemma(self) -> None:
        # Disable gradients
        with torch.no_grad():
            # Helper transform
            to_pil = ToPILImage()

            # Load model
            _, _, model, tokenizer = model_utils.load_model(
                model_name="medgemma", device=self.device
            )
            self.set_function_reference(model_name="medgemma")

            for wsi_path in tqdm(
                os.listdir(self.wsi_folder),
                total=len(os.listdir(self.wsi_folder)),
                desc="Generating reports with medgemma",
            ):
                pe = PatchExtractor(
                    wsi_path=os.path.join(self.wsi_folder, wsi_path), patch_size=1024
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
                self.report_dataframe_dict["medgemma"].append(report)
                self.report_dataframe_index_dict["medgemma"].append(wsi_path)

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

                # Iterate over embeddings
                for embedding_path in tqdm(
                    os.listdir(os.path.join(self.embeddings_folder, folder)),
                    desc=f"Generating reports for model: {folder}",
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
                    self.report_dataframe_dict[folder].append(report)
                    self.report_dataframe_index_dict[folder].append(
                        embedding_path.split("/")[-1]
                    )  # ?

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
            self._process_medgemma()
        # Generate reports
        if self.embeddings_folder is not None:
            self._generate_reports()

        logging.info("Generation finished")

        # Write reports
        for model in self.models_to_use:
            pd.DataFrame(
                data=self.report_dataframe_dict[model],
                index=self.report_dataframe_index_dict[model],
            ).to_csv(os.path.join(self.store_path, model + "_reports.csv"))

        logging.info(f"Reports written at {self.store_path}")
        return

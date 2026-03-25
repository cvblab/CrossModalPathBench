from pathlib import Path
from typing import List
import logging
import re
import os

import torch
from torchvision import transforms
from timm.data.constants import (
    IMAGENET_INCEPTION_MEAN,
    IMAGENET_INCEPTION_STD,
)  # For MUSK model
from pydantic import Field, field_validator, ValidationInfo
from pydantic_settings import BaseSettings, SettingsConfigDict
from huggingface_hub import login as hf_login

# Env variable parsing
TRUTHY_VALUES = ("true", "1", "t", "yes", "y")  # Add more entries if you want
FALSY_VALUES = ("false", "0", "f", "n", "no")  # Add more entries if you want
VALID_VALUES = TRUTHY_VALUES + FALSY_VALUES

# Add Root Dir for correct relative imports
ROOT_DIR = Path(__file__).parent.parent
DATA_PATH = Path(__file__).parent.parent.parent

# GDC URLs and params
GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data/"
GDC_DOWNLOAD_HEADERS = {"Content-Type": "application/json"}
GDC_TIMEOUT = 60

# Commit hashes of the HF Repos (CWE-494)
KEEP_HASH = "28a25d95cc6ba27a7e6fab3f144e13dbafd8b21e"
VIRCHOW_HASH = "3158645804b69e3f3bc4439d4116edddf0840a72"
TITAN_CONCH_HASH = "dac6773d9961cfc75503440676ff157a2c6e8d2e"
GIGAPATH_HASH = "eba85dd46097c3eedfcc2a3a9a930baecb6bcc19"
MUSK_HASH = "de1ffed28608c197d2903f6fa42b491a3fbf0fb8"
PRISM_HASH = "b5ef311e78a0811c71ecf618f6f7140e9ebb5fc6"
MEDGEMMA_HASH = "e9792da5fb8ee651083d345ec4bce07c3c9f1641"


# Model dictionary
HASH_DICT = {
    "keep": KEEP_HASH,
    "conch": TITAN_CONCH_HASH,
    "virchow": VIRCHOW_HASH,
    "musk": MUSK_HASH,
    "titan": TITAN_CONCH_HASH,
    "prism": PRISM_HASH,
    "medgemma": MEDGEMMA_HASH,
}


# References for the models
KEEP_REFERENCE = "Astaxanthin/KEEP"
TITAN_CONCH_REFERENCE = "MahmoodLab/TITAN"
VIRCHOW_REFERENCE = f"hf_hub:paige-ai/Virchow2@{VIRCHOW_HASH}"
GIGAPATH_REFERENCE = "hf_hub:prov-gigapath/prov-gigapath"
MUSK_REFERENCE = "hf_hub:xiangjx/musk"  # f"hf_hub:xiangjx/musk@{MUSK_HASH}"
PRISM_REFERENCE = "paige-ai/Prism"
MEDGEMMA_REFERENCE = "google/medgemma-1.5-4b-it"

# WSI_LLAVA_WEIGHTS path
WSI_LLAVA_WEIGHTS = os.environ.get("WSI_LLAVA_WEIGHTS_PATH")
if WSI_LLAVA_WEIGHTS is None:
    raise ValueError("WSI_LLAVA_WEIGHTS_PATH environment variable is not set!")
if not os.path.isdir(WSI_LLAVA_WEIGHTS):
    raise ValueError("WSI_LLAVA_WEIGHTS_PATH is not a directory!")

# Path to musk tokenizer .spm
MUSK_TOKENIZER_PATH = os.environ.get("MUSK_TOKENIZER_PATH")
if MUSK_TOKENIZER_PATH is None:
    raise ValueError("MUSK_TOKENIZER_PATH environment variable is not set!")
if not os.path.exists(MUSK_TOKENIZER_PATH):
    raise ValueError("MUSK_TOKENIZER_PATH not found!")

# Model dictionary
MODEL_DICT = {
    "keep": KEEP_REFERENCE,
    "conch": TITAN_CONCH_REFERENCE,
    "virchow": VIRCHOW_REFERENCE,
    "gigapath_patch": GIGAPATH_REFERENCE,
    "gigapath_slide": GIGAPATH_REFERENCE,
    "musk": MUSK_REFERENCE,
    "titan": TITAN_CONCH_REFERENCE,
    "prism": PRISM_REFERENCE,
    "wsi_llava": WSI_LLAVA_WEIGHTS,
    "medgemma": MEDGEMMA_REFERENCE,
}

MP_MODELS = ["keep", "conch_titan", "virchow_prism", "gigapath", "musk", "wsi_llava"]
NO_TEXT_EMBEDDING = [
    "virchow",
    "conch",
    "prism",
    "gigapath_patch",
    "gigapath_slide",
    "wsi_llava",
    "medgemma",
]
NO_METADATA = ["wsi_llava"]
MISSING_REPORT_VALUE = "unknown"

# Tokenizers Max Length
MUSK_TOKENIZER_MAX_LENGTH = 512  # DO NOT change this, if this is set to, for example, 1024, you will get a CUDA kernel error.
TOKENIZER_MAX_LENGTH = 1024


# https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py
class MaybeToTensor(transforms.ToTensor):
    """
    Convert a ``PIL Image`` or ``numpy.ndarray`` to tensor, or keep as is if already a tensor.
    """

    def __call__(self, pic):
        """
        Args:
            pic (PIL Image, numpy.ndarray or torch.tensor): Image to be converted to tensor.
        Returns:
            Tensor: Converted image.
        """
        if isinstance(pic, torch.Tensor):
            return pic
        return super().__call__(pic)


# Patch Generator default Transforms
PATCH_TRANSFORMS = transforms.Compose([transforms.ToTensor()])

KEEP_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(size=224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(224, 224)),
        MaybeToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

VIRCHOW_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(
            size=224,
            interpolation=transforms.InterpolationMode.BICUBIC,
            max_size=None,
            antialias=True,
        ),
        transforms.CenterCrop(size=(224, 224)),
        MaybeToTensor(),
        transforms.Normalize(
            mean=(0.4850, 0.4560, 0.4060), std=(0.2290, 0.2240, 0.2250)
        ),
    ]
)

CONCH_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(
            size=448,
            interpolation=transforms.InterpolationMode.BILINEAR,
            max_size=None,
            antialias=True,
        ),
        transforms.CenterCrop(size=(448, 448)),
        MaybeToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)
GIGAPATH_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        MaybeToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

# Taken from official MUSK repo
MUSK_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(384, interpolation=3, antialias=True),
        transforms.CenterCrop((384, 384)),
        MaybeToTensor(),
        transforms.Normalize(mean=IMAGENET_INCEPTION_MEAN, std=IMAGENET_INCEPTION_STD),
    ]
)

# CLIP encoder of WSI-LLaVa works with 336x336 patch size
WSI_LLAVA_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(
            size=336, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
        ),
        transforms.CenterCrop(size=(336, 336)),
        MaybeToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ]
)

MEDGEMMA_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((896, 896)),
        transforms.CenterCrop(896),
        MaybeToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


MODEL_PRIORITY = {
    "keep": 0,
    "conch": 0,
    "virchow": 0,
    "gigapath_patch": 0,
    "gigapath_slide": 1,
    "musk": 0,
    "titan": 1,
    "prism": 1,
    "wsi_llava": 1,
    "medgemma": 1,
}


# PyDantic .env file validator
class PipelineSettings(BaseSettings):
    token: str = Field(alias="HUGGINGFACE_TOKEN")
    models_to_use: List[str] = Field(alias="MODELS_TO_USE")
    devices: List[str] = Field(alias="DEVICES")
    pipeline_store_path: Path = Field(alias="PIPELINE_STORE_PATH")
    patch_sizes: List[int] | None = Field(default=[256, 512, 1024], alias="PATCH_SIZES")
    tcga_wsi_report_dataframe: Path | None = Field(
        default=None, alias="TCGA_DATAFRAME_PATH"
    )
    wsi_directory: Path | None = Field(default=None, alias="WSI_DIRECTORY_PATH")
    report_dataframe: Path | None = Field(default=None, alias="REPORT_DATAFRAME_PATH")
    enable_observability: bool = Field(default=False, alias="ENABLE_OBSERVABILITY")
    exporter_port: int | None = Field(default=9090, alias="EXPORTER_PORT")
    bind_address: str | None = Field(default="0.0.0.0", alias="BIND_ADDRESS")  # nosec
    push_gateway_url: str | None = Field(default=None, alias="PUSH_GATEWAY_URL")

    push_gateway_job: str | None = Field(default=None, alias="PUSH_GATEWAY_JOB")

    batch_size: int | None = Field(default=32, alias="BATCH_SIZE")

    # Patch extractor parameters
    area_threshold: int | None = Field(default=10, alias="AREA_THRESHOLD")
    hole_area_threshold: int | None = Field(default=16, alias="HOLE_AREA_THRESHOLD")
    max_holes: int | None = Field(default=8, alias="MAX_HOLES")
    white_threshold: int | None = Field(default=5, alias="WHITE_THRESHOLD")
    black_threshold: int | None = Field(default=40, alias="BLACK_THRESHOLD")

    # Arguments for GDCWrapper
    max_retries: int | None = Field(default=5, alias="MAX_RETRIES")

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",  # For now
    )

    @field_validator("token")
    @classmethod
    # Login with the provided token
    def login_with_token(cls, token: str) -> None:
        hf_login(token)
        return

    @field_validator("models_to_use")
    @classmethod
    def parse_models(cls, models_to_use: List[str]) -> List[str]:

        # Remove whitespace and lowercase, to avoid case sensitive errors
        models_to_use = [model.strip().lower() for model in models_to_use]

        # Check if models are implemented, hashing in dictionary is faster than linear checking the keys
        for model in models_to_use:
            try:
                MODEL_DICT[model]
            except KeyError:
                logging.exception(
                    f"model '{model}' is not implemented, available models are: {list(MODEL_DICT.keys())}"
                )
                raise KeyError(
                    f"model '{model}' is not implemented, available models are: {list(MODEL_DICT.keys())}"
                )

        # If we load TITAN or PRISM or Gigapath_slide, they need also their patch encoders (conch and virchow2), in case we forgot
        # to put them in the list we add them
        if "titan" in models_to_use and "conch" not in models_to_use:
            models_to_use = ["conch"] + models_to_use
            logging.warning(
                "Added conch to models because titan was asked without conch"
            )

        if "prism" in models_to_use and "virchow" not in models_to_use:
            models_to_use = ["virchow"] + models_to_use
            logging.warning(
                "Added virchow to models because prism was asked without virchow"
            )

        if "gigapath_slide" in models_to_use and "gigapath_patch" not in models_to_use:
            models_to_use = ["gigapath_patch"] + models_to_use
            logging.warning(
                "Added gigapath_patch to models because gigapath_slide was asked without gigapath_patch"
            )

        # Sort models by priority to avoid dependency issues (slide encoders depend on their patch encoders, that's the idea)
        models_to_use = sorted(models_to_use, key=lambda model: MODEL_PRIORITY[model])
        logging.info(f"Model order: {models_to_use}")

        return models_to_use

    @field_validator("devices")
    @classmethod
    def check_devices(cls, devices: List[str]) -> List[str]:
        pattern = re.compile(r"^cuda:\d+$")
        for device in devices:
            if not pattern.match(device):
                raise ValueError(
                    f"Invalid device format: '{device}'. "
                    f"The format must match the pattern 'cuda:N' (e.g., cuda:0, cuda:1)."
                )

        # Ensure no duplicates (e.g., ["cuda:0", "cuda:0"])
        if len(devices) != len(set(devices)):
            raise ValueError("Duplicate devices found in the list.")

        return devices

    @field_validator("pipeline_store_path")
    @classmethod
    def ensure_directory_exists(cls, dir: Path) -> Path:
        # If the path is relative in .env, make it relative to project root
        if not dir.is_absolute():
            dir = ROOT_DIR / dir

        # Create pipeline_store_path
        dir.mkdir(parents=True, exist_ok=True)
        return dir

    @field_validator("wsi_directory")
    @classmethod
    def check_wsi_directory(cls, wsi_directory: Path) -> Path | None:

        # Create wsi_directory_path if not exists
        if wsi_directory is not None:
            wsi_directory.mkdir(parents=True, exist_ok=True)
        return wsi_directory


class MultiProcPipelineSettings(PipelineSettings):
    models_to_use: List[str] = Field(alias="MODELS_TO_USE")
    devices: List[str] = Field(alias="DEVICES")

    @field_validator("models_to_use")
    @classmethod
    def parse_models(cls, models_to_use: List[str]) -> List[str]:
        # keep, conch_titan, virchow_prism, gigapath, musk
        # Remove whitespace and lowercase, to avoid case sensitive errors
        models_to_use = [model.strip().lower() for model in models_to_use]

        # Check if models are implemented, hashing in dictionary is faster than linear checking the keys
        for model in models_to_use:
            if model not in MP_MODELS:
                logging.exception(
                    f"model '{model}' is not implemented, available models are: {MP_MODELS}"
                )
                raise ValueError(
                    f"model '{model}' is not implemented, available models are: {MP_MODELS}"
                )

        return models_to_use

    @field_validator("devices")
    @classmethod
    def check_devices(cls, devices: List[str], info: ValidationInfo) -> List[str]:
        pattern = re.compile(r"^cuda:\d+$")
        for device in devices:
            if not pattern.match(device):
                raise ValueError(
                    f"Invalid device format: '{device}'. "
                    f"The format must match the pattern 'cuda:N' (e.g., cuda:0, cuda:1)."
                )

        # Ensure no duplicates (e.g., ["cuda:0", "cuda:0"])
        if len(devices) != len(set(devices)):
            raise ValueError("Duplicate devices found in the list.")

        idx = 0
        while len(devices) < len(info.data["models_to_use"]):
            devices.append(devices[idx])
            idx += 1

        return devices

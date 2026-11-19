from pathlib import Path
from typing import List, Any, Optional
import logging
import re
import os
import sys

import torch
from torchvision import transforms
from timm.data.constants import (
    IMAGENET_INCEPTION_MEAN,
    IMAGENET_INCEPTION_STD,
)  # For MUSK model
from pydantic import Field, field_validator, ValidationInfo
from pydantic_settings import BaseSettings, SettingsConfigDict
from huggingface_hub import login as hf_login

# PIL Decompression bomb check, TODO: Add as kwarg
from PIL import Image

Image.MAX_IMAGE_PIXELS = 3012987447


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
PLIP_HASH = "67ade53ddd32195868f422585f72698ef5d15094"
PATHCLIP_HASH = "1b5a57a5126d134b936dcc0b3b288bdcd630ab8c"
BIOMEDCLIP_HASH = "9f341de24bfb00180f1b847274256e9b65a3a32e"
QUILTNET_HASH = "8ce77289ce35a90b2f1db1137dfa4bc2df175e33"
PATHOR1_HASH = "8c9d18432daa80f211dbcfcfcb40af42b9d1b9b7"
VIRCHOW_HASH = "19eebc84ae33e79f1b2d866e6ff90ae50e522f9a"
CONCHv1_HASH = "f9ca9f877171a28ade80228fb195ac5d79003357"
TITAN_CONCH_HASH = "dac6773d9961cfc75503440676ff157a2c6e8d2e"
GIGAPATH_HASH = "eba85dd46097c3eedfcc2a3a9a930baecb6bcc19"
HISTGEN_HASH = "2553e001996b79160cda8bb93d245d63c842f9e8"
MUSK_HASH = "de1ffed28608c197d2903f6fa42b491a3fbf0fb8"
PRISM_HASH = "b5ef311e78a0811c71ecf618f6f7140e9ebb5fc6"
WSI_LLAVA_HASH = "32b3c4cfe6cb98e95207314dfb658b769aa9462e"
MEDGEMMA_HASH = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"

# Model dictionary
HASH_DICT = {
    "keep": KEEP_HASH,
    "plip": PLIP_HASH,
    "pathclip": PATHCLIP_HASH,
    "biomedclip": BIOMEDCLIP_HASH,
    "quiltnet": QUILTNET_HASH,
    "pathor1": PATHOR1_HASH,
    "conchv1": CONCHv1_HASH,
    "conchv1_5": TITAN_CONCH_HASH,
    "virchow": VIRCHOW_HASH,
    "gigapath_patch": GIGAPATH_HASH,
    "histgen_dino": HISTGEN_HASH,
    "musk": MUSK_HASH,
    "titan": TITAN_CONCH_HASH,
    "prism": PRISM_HASH,
    "gigapath_slide": GIGAPATH_HASH,
    "histgen": HISTGEN_HASH,
    "wsi_llava": WSI_LLAVA_HASH,
    "medgemma": MEDGEMMA_HASH,
}


# References for the models
KEEP_REFERENCE = "Astaxanthin/KEEP"
PLIP_REFERENCE = "vinid/plip"
PATHCLIP_REFERENCE = "jamessyx/pathclip"
BIOMEDCLIP_REFERENCE = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
QUILTNET_REFERENCE = "wisdomik/QuiltNet-B-32"
PATHOR1_REFERENCE = "WenchuanZhang/Patho-CLIP-L"
CONCHV1_REFERENCE = "hf_hub:MahmoodLab/conch"
TITAN_CONCH_REFERENCE = "MahmoodLab/TITAN"
VIRCHOW_REFERENCE = f"hf_hub:paige-ai/Virchow@{VIRCHOW_HASH}"
GIGAPATH_REFERENCE = "hf_hub:prov-gigapath/prov-gigapath"
MUSK_REFERENCE = "hf_hub:xiangjx/musk"  # f"hf_hub:xiangjx/musk@{MUSK_HASH}"
PRISM_REFERENCE = "paige-ai/Prism"
HISTGEN_REFERENCE = "david4real/HistGen"
WSI_LLAVA_REFERENCE = "Lucas-yuc/wsi-llava-v1.5-7b-14"
MEDGEMMA_REFERENCE = "google/medgemma-1.5-4b-it"

HISTGEN_PATH = os.environ.get("HISTGEN_PATH")
if HISTGEN_PATH is None:
    print("WARNING: HISTGEN_PATH variable is not set.", file=sys.stderr)
elif not os.path.exists(HISTGEN_PATH):
    print("WARNING: HISTGEN_PATH does not exist.", file=sys.stderr)

# Model dictionary
MODEL_DICT = {
    "keep": KEEP_REFERENCE,
    "plip": PLIP_REFERENCE,
    "pathclip": PATHCLIP_REFERENCE,
    "biomedclip": BIOMEDCLIP_REFERENCE,
    "quiltnet": QUILTNET_REFERENCE,
    "pathor1": PATHOR1_REFERENCE,
    "conchv1": CONCHV1_REFERENCE,
    "conchv1_5": TITAN_CONCH_REFERENCE,
    "virchow": VIRCHOW_REFERENCE,
    "gigapath_patch": GIGAPATH_REFERENCE,
    "gigapath_slide": GIGAPATH_REFERENCE,
    "histgen_dino": HISTGEN_REFERENCE,
    "musk": MUSK_REFERENCE,
    "titan": TITAN_CONCH_REFERENCE,
    "prism": PRISM_REFERENCE,
    "histgen": HISTGEN_REFERENCE,
    "wsi_llava": WSI_LLAVA_REFERENCE,
    "medgemma": MEDGEMMA_REFERENCE,
}

MP_MODELS = [
    "keep",
    "plip",
    "pathclip",
    "biomedclip",
    "quiltnet",
    "pathor1",
    "conchv1",
    "conchv1_5",
    "conchv1_5-titan",
    "virchow",
    "virchow-prism",
    "gigapath",
    "musk",
    "histgen_dino",
    "wsi_llava",
]
GEN_MODELS = ["histgen", "wsi_llava", "medgemma"]

NO_IMAGE_EMBEDDING = ["histgen", "wsi_llava"]
NO_TEXT_EMBEDDING = [
    "virchow",
    "conchv1_5",
    "gigapath_patch",
    "gigapath_slide",
    "histgen_dino",
]

PATCH_MODELS = [
    "virchow",
    "conchv1",
    "conchv1_5",
    "plip",
    "pathclip",
    "biomedclip",
    "quiltnet",
    "pathor1",
    "keep",
    "musk",
    "gigapath_patch",
    "histgen_dino",
]

SLIDE_MODELS = ["titan", "prism", "gigapath_slide"]

REPORT_MODELS = [
    "titan",
    "prism",
    "keep",
    "musk",
    "conchv1",
    "plip",
    "pathclip",
    "biomedclip",
    "quiltnet",
    "pathor1",
]

SPECIAL_CASE_MODELS = {
    "gigapath": [("slide_embeddings", "gigapath")],
    "conchv1_5-titan": [
        ("patch_embeddings", "conchv1_5"),
        ("slide_embeddings", "titan"),
        ("report_embeddings", "titan"),
    ],
    "virchow-prism": [
        ("patch_embeddings", "virchow"),
        ("slide_embeddings", "prism"),
        ("report_embeddings", "prism"),
    ],
}
MISSING_REPORT_VALUE = "unknown"

# Tokenizers Max Length
MUSK_TOKENIZER_MAX_LENGTH = 512  # DO NOT change this, if this is set to, for example, 1024, you will get a CUDA kernel error.
TOKENIZER_MAX_LENGTH = 2048

# Default WSI_LLaVa and MedGemma 1.5 prompt
WSI_LLAVA_PROMPT = "Generate a comprehensive pathology report for this slide."
MEDGEMMA_PROMPT = "Analyze these pathology patches and given an estimated gleason score, TIMM Staging, the type of organ you see, and the amount of proliferation and differentiation."

# Gemma 4 prompt for synthesizing reports
GEMMA_4_SYSTEM_PROMPT = """You are an expert clinical pathologist.
Your task is to review diagnostic metadata in a json-like structure, synthesize it, and write a concise,
one-paragraph medical summary that correctly contains all the information from the metadata.
Focus on the organ, the diagnosis, grading, and significant findings.
Keep it objective, professional, and dense with information. Use ONLY the information available in the given metadata.
It is very important that you DO NOT invent any details or any clinical or medical conclusions."""

# We use the default sampling parameters that are recommended in the official ollama gemma 4 page:
# https://ollama.com/library/gemma4
GEMMA_4_GEN_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}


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

PLIP_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((224, 224)),
        MaybeToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ]
)

PATHCLIP_TRANSFORMS = PLIP_TRANSFORMS
BIOMEDCLIP_TRANSFORMS = PLIP_TRANSFORMS
QUILTNET_TRANSFORMS = PLIP_TRANSFORMS
PATHOR1_TRANSFORMS = PLIP_TRANSFORMS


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

CONCHV1_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(
            size=448,
            interpolation=transforms.InterpolationMode.BICUBIC,
            max_size=None,
            antialias=True,
        ),
        transforms.CenterCrop(size=(448, 448)),
        MaybeToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ]
)

CONCHV1_5_TRANSFORMS = transforms.Compose(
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

# Taken from HistGen repo
HISTGEN_DINO_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=3),
        MaybeToTensor(),
        # transforms.Normalize(mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225))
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
MEDGEMMA_MAX_PATCHES = 125

MODEL_PRIORITY = {
    "keep": 0,
    "plip": 0,
    "pathclip": 0,
    "biomedclip": 0,
    "quiltnet": 0,
    "pathor1": 0,
    "conchv1": 0,
    "conchv1_5": 0,
    "virchow": 0,
    "gigapath_patch": 0,
    "gigapath_slide": 1,
    "musk": 0,
    "histgen_dino": 0,
    "titan": 1,
    "prism": 1,
    "wsi_llava": 1,
    "medgemma": 1,
}


# PyDantic .env file validator
class PipelineSettings(BaseSettings):
    # Required
    token: str = Field(alias="HUGGINGFACE_TOKEN")
    models_to_use: List[str] = Field(alias="MODELS_TO_USE")
    devices: List[str] = Field(alias="DEVICES")
    pipeline_store_path: Path = Field(alias="PIPELINE_STORE_PATH")

    # Optional
    patch_sizes: Optional[List[int]] = Field(
        default=[256, 512, 1024], alias="PATCH_SIZES"
    )
    tcga_wsi_report_dataframe: Optional[Path] = Field(
        default=None, alias="TCGA_DATAFRAME_PATH"
    )
    slide_batch_size: Optional[int] = Field(
        default=8, alias="SLIDE_BATCH_SIZE"
    )  # How many slides in total to download in each batch
    max_workers: Optional[int] = Field(
        default=2, alias="MAX_WORKERS"
    )  # How many connections to download a WSI

    wsi_directories: Optional[List[str]] = Field(
        default=None, alias="WSI_DIRECTORIES_PATHS"
    )
    report_dataframe: Optional[Path] = Field(
        default=None, alias="REPORT_DATAFRAME_PATH"
    )
    enable_observability: Optional[bool] = Field(
        default=False, alias="ENABLE_OBSERVABILITY"
    )
    exporter_port: Optional[int] = Field(default=9090, alias="EXPORTER_PORT")
    bind_address: Optional[str] = Field(default="0.0.0.0", alias="BIND_ADDRESS")  # nosec
    push_gateway_url: Optional[str] = Field(default=None, alias="PUSH_GATEWAY_URL")

    push_gateway_job: Optional[str] = Field(default=None, alias="PUSH_GATEWAY_JOB")

    patch_batch_size: Optional[int] = Field(default=32, alias="PATCH_BATCH_SIZE")
    force_patching_at_20x: Optional[bool] = Field(
        default=False, alias="FORCE_PATCHING_AT_20X"
    )

    force_downsample: Optional[int] = Field(
        default=-1, alias="FORCE_DOWNSAMPLE"
    )  # Manually set a downsample, if set, ignores force_patching_at_20x

    # Model kwargs
    # Output musk embeddings for retrieval
    musk_retrieval: Optional[bool] = Field(default=False, alias="MUSK_RETRIEVAL")
    # Save Virchow embeddings or not (they take a lot of space, and Virchow is only used as feature extractor). Used if virchow-prism is used
    save_virchow_embs: Optional[bool] = Field(default=True, alias="SAVE_VIRCHOW_EMBS")
    # For the patch encoders, save the mean pooling vector instead of all the patch embeddings
    save_patch_mean_pool_only: Optional[bool] = Field(
        default=False, alias="SAVE_PATCH_MEAN_POOL_ONLY"
    )
    # Arguments for GDCWrapper
    max_retries: Optional[int] = Field(default=10, alias="MAX_RETRIES")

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
                raise KeyError(
                    f"model '{model}' is not implemented, available models are: {list(MODEL_DICT.keys())}"
                )

        # Remove models that are not implemented to extract embeddings
        models_to_use = [
            model for model in models_to_use if model not in NO_IMAGE_EMBEDDING
        ]

        # If we load TITAN or PRISM or Gigapath_slide, they need also their patch encoders (conch and virchow), in case we forgot
        # to put them in the list we add them
        if "titan" in models_to_use and "conchv1_5" not in models_to_use:
            models_to_use = ["conchv1_5"] + models_to_use
            logging.warning(
                "Added conchv1_5 to models because titan was asked without conchv1_5"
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
            raise ValueError(f"Error, {dir} must be an absolute path")

        # Create pipeline_store_path
        dir.mkdir(parents=True, exist_ok=True)
        return dir

    @field_validator("wsi_directories")
    @classmethod
    def check_wsi_directories(cls, wsi_directories: Any) -> List[str] | None:

        if wsi_directories is None:
            return wsi_directories

        for directory in wsi_directories:
            if not os.path.isabs(directory):
                raise ValueError(f"Error, {directory} is not absolute path")

            # Create directory if not exists
            os.makedirs(directory, exist_ok=True)

        # Check if all the names of the files in the directories are unique
        all_files = [
            path.split("/")[-1]
            for directory in wsi_directories
            for path in os.listdir(directory)
        ]
        if len(set(all_files)) != len(all_files):
            raise ValueError(
                f"Error, some files have the same name, this will lead to overwriting errors, make sure the names of the files  at {wsi_directories} are unique"
            )

        return wsi_directories


class MultiProcPipelineSettings(PipelineSettings):
    models_to_use: List[str] = Field(alias="MODELS_TO_USE")
    devices: List[str] = Field(alias="DEVICES")

    @field_validator("models_to_use")
    @classmethod
    def parse_models(cls, models_to_use: List[str]) -> List[str]:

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

        # Remove duplicates
        if "conchv1_5" in models_to_use and "conchv1_5-titan" in models_to_use:
            models_to_use.remove("conchv1_5")

        if "virchow" in models_to_use and "virchow-prism" in models_to_use:
            models_to_use.remove("virchow")

        # Remove models that are not implemented to extract embeddings
        models_to_use = [
            model for model in models_to_use if model not in NO_IMAGE_EMBEDDING
        ]
        logging.info(f"Parsed models: {models_to_use}")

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


class GenPipelineSettings(PipelineSettings):
    token: str = Field(alias="HUGGINGFACE_TOKEN")
    models_to_use: List[str] = Field(alias="MODELS_TO_USE")
    devices: List[str] = Field(alias="DEVICES")
    pipeline_store_path: Path = Field(alias="PIPELINE_STORE_PATH")
    embeddings_folder: Path | None = Field(default=None, alias="EMBEDDINGS_FOLDER")
    wsi_llava_prompt: str | None = Field(
        default=WSI_LLAVA_PROMPT, alias="WSI_LLAVA_PROMPT"
    )
    wsi_llava_max_new_tokens: int | None = Field(
        default=1024, alias="WSI_LLAVA_MAX_NEW_TOKENS"
    )
    wsi_llava_temperature: float | None = Field(
        default=0.1, alias="WSI_LLAVA_TEMPERATURE"
    )

    @field_validator("models_to_use")
    @classmethod
    def parse_models(cls, models_to_use: List[str]) -> List[str]:
        # histgen, wsi_llava
        # Remove whitespace and lowercase, to avoid case sensitive errors
        models_to_use = [model.strip().lower() for model in models_to_use]

        # Check if models are implemented, hashing in dictionary is faster than linear checking the keys
        for model in models_to_use:
            if model not in GEN_MODELS:
                logging.exception(
                    f"model '{model}' is not implemented, available models are: {GEN_MODELS}"
                )
                raise ValueError(
                    f"model '{model}' is not implemented, available models are: {GEN_MODELS}"
                )

        # Remove models that are not implemented to generate reports
        models_to_use = [model for model in models_to_use if model in GEN_MODELS]
        logging.info(f"Parsed models: {models_to_use}")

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
        # Path must be absolute
        if not dir.is_absolute():
            raise ValueError(f"Error, {dir} must be an absolute path")

        # Create pipeline_store_path
        dir.mkdir(parents=True, exist_ok=True)
        return dir

    @field_validator("embeddings_folder")
    @classmethod
    def ensure_embeddings_match(cls, embeddings_folder: Path | None) -> Path | None:
        if embeddings_folder is None:
            return embeddings_folder

        # Path must be absolute
        if not embeddings_folder.is_absolute():
            raise ValueError(f"Error, {embeddings_folder} must be an absolute path")

        for folder in os.listdir(embeddings_folder):
            # Folder should match the models
            if folder not in GEN_MODELS:
                raise ValueError(
                    f"folder: '{os.path.join(embeddings_folder, folder)}' is not one of the implemented models: '{GEN_MODELS}', please check if the name matches the models"
                )

        return embeddings_folder

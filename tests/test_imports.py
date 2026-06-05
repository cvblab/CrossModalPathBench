import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "torchvision",
        "logging",
        "pydantic",
        "pydantic_settings",
        "requests",
        "numpy",
        "prometheus_client",
        "dotenv",
        "pyvips",
        "transformers",
        "tokenizers",
        "sklearn",
        "pandas",
        "openslide",
        "cv2",
        "nltk",
        "sentencepiece",
        "fairscale",
        "timm",
        "re",
        "faiss",
        "torchmetrics",
        "safetensors",
        # Repos
        "CLAM.WholeSlideImage",
        "HistGen.dinov2.vision_transformer",
        "llava.model.builder",
        "musk",
        "gigapath",
    ],
)
def test_module_import(module_name):
    try:
        __import__(module_name)
    except ModuleNotFoundError:
        pytest.fail(f"{module_name} could not be imported")

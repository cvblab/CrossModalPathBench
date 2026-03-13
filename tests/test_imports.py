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
        "sentencepiece",
        "fairscale",
        "musk",
        "gigapath",
        "timm",
        "re",
    ],
)
def test_module_import(module_name):
    try:
        __import__(module_name)
    except ModuleNotFoundError:
        pytest.fail(f"{module_name} could not be imported")

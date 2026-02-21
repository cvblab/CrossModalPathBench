import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "torchvision",
        "pydantic",
        "requests",
        "numpy",
        "prometheus_client",
        "dotenv",
        "pyvips",
        "transformers",
        "pandas",
        "openslide",
    ],
)
def test_module_import(module_name):
    try:
        __import__(module_name)
    except ModuleNotFoundError:
        pytest.fail(f"{module_name} could not be imported")

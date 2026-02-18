import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "pydantic",
        "requests",
        "numpy",
        "prometheus_client",
        "pyvips",
        "transformers",
        "pandas",
        "openslide",
    ],
)
def test_module_import(module_name):
    try:
        __import__(module_name)
    except ImportError:
        pytest.fail(f"{module_name} could not be imported")

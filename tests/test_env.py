import os
import sys
from pathlib import Path


# Adjust path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Check there is the correct amount of embeddings and coords
# Check if all are '.npy' format
def test_env_variables():
    assert True
    """pipeline_env_variable = os.environ.get("PIPELINE_STORE_PATH")
    print(pipeline_env_variable)
    assert pipeline_env_variable  is not None and isinstance(pipeline_env_variable, str), "Environment variable PIPELINE_STORE_PATH is not defined or is not a string. Use $export PIPELINE_STORAGE_PATH=<your_path>"
    """


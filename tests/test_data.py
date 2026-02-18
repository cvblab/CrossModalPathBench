import pytest
import os
import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from openslide import OpenSlide
# Adjust path
sys.path.append(str(Path(__file__).parent.parent.parent))

# TODO: Fix test
def test_formats(path_to_data: str):
    """
    Tests if the format of data can be read by openslide
    openslide.OpenSlide.detect_format('/workspace/output.tif') is None
    """

    assert os.path.exists(path_to_data), f"Path {path_to_data} not found"
    assert all(
        [OpenSlide.detect_format(os.path.join(path_to_data, path)) is not None for path in os.listdir(path_to_data)]
    ), \
    f"Some files in {path_to_data} are not supported by OpenSlide, consider converting with VIPS"""

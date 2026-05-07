import os
import sys
from pathlib import Path, PosixPath

# Adjust path to reach data and config
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.utils import repair_tif
from config.config import MISSING_REPORT_VALUE

import pandas as pd
from openslide import OpenSlide
from openslide.lowlevel import OpenSlideUnsupportedFormatError


def load_wsi(path: str, repair_store_path: str = None) -> OpenSlide:
    """
    Loads a WSI using OpenSlide.

    :param path: Path to the WSI
    :param repair_store_path: If OpenSlide cannot open a file, we repair, and save a repaired version in this path. If set to none, variable 'path' is used
    :type path: str
    :type repair_store_path: None
    :return: The WSI instance as an OpenSlide object
    :rtype: OpenSlide
    :raises: OpenSlideUnsupportedFormatError: Format can't be read
    """
    # Check args
    if not isinstance(path, str):
        raise TypeError(f"argument 'path' must be of type 'str', found {type(path)}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist")

    # We first check if OpenSlide can open it
    if OpenSlide.detect_format(filename=path) is None:
        # Sometimes OpenSlide cannot open a tif or tiff file, we use VIPS to repair the file.
        if path.endswith(".tif") or path.endswith(".tiff"):
            if repair_store_path is None:
                repair_tif(path)
                return OpenSlide(filename=path)
            else:
                repair_tif(path, dest_path=repair_store_path)
                return OpenSlide(filename=repair_store_path)

        # Unknown format or file too large
        else:
            raise OpenSlideUnsupportedFormatError(
                f"{path} is not a supported format by OpenSlide, cannot proceed"
            )
    else:
        return OpenSlide(filename=path)


def prepare_csv(csv_path: str | PosixPath) -> pd.DataFrame:
    """
    Prepares a csv to be used by the pipeline

    :param csv_path: Path to csv
    :type csv_path: str | PosixPath
    """
    df = pd.read_csv(csv_path)
    df.drop_duplicates(inplace=True)
    try:
        df["report"] = df["report"].apply(
            lambda x: x if isinstance(x, str) else MISSING_REPORT_VALUE
        )
    except KeyError:
        return df

    return df

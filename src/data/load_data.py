import os
import sys
from pathlib import Path, PosixPath

# Adjust path to reach data and config
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import COORDS_PATH, EMBEDDING_PATH, WSI_INFO, WSI_REPORTS
from src.utils.utils import repair_tif

import numpy as np
from torch import from_numpy
import pandas as pd
from openslide import OpenSlide
from openslide.lowlevel import OpenSlideUnsupportedFormatError


def load_slide_embeddings(slide_id: str, return_embeddings_as_tensors: bool = False):
    """
    Loads embeddings and coords of the patches of a WSI, given its slide_id.

    :param slide_id: ID of the WSI slide
    :type slide_id: str
    :param return_embeddings_as_tensors: Whether to return the embeddings as tensors (True) or as a np array (False)
    :type return_embeddings_as_tensors: bool
    :return: Embeddings of the slide patches
    :rtype: np.ndarray | torch.Tensor
    :return: Coords of the slide patches
    :rtype: np.ndarray
    """

    # Check args
    if not isinstance(slide_id, str):
        raise TypeError(
            f"argument 'slide_id' must be of type 'str', found {type(slide_id)}"
        )

    # In case we already put '.npy' at end
    if not slide_id.endswith(".npy"):
        slide_id += ".npy"

    # Check if paths exist
    if not os.path.exists(path=os.path.join(EMBEDDING_PATH, slide_id)):
        raise FileNotFoundError(f"Slide embeddings not found at path {EMBEDDING_PATH}")
    if not os.path.exists(path=os.path.join(COORDS_PATH, slide_id)):
        raise FileNotFoundError(f"Slide coords not found at path {COORDS_PATH}")

    # Coords and embeddings
    if return_embeddings_as_tensors:
        return np.load(file=os.path.join(COORDS_PATH, slide_id)), from_numpy(
            np.load(file=os.path.join(EMBEDDING_PATH, slide_id))
        )
    else:
        return np.load(file=os.path.join(COORDS_PATH, slide_id)), np.load(
            file=os.path.join(EMBEDDING_PATH, slide_id)
        )


def load_wsi_info() -> pd.DataFrame:
    """
    Loads wsi_info.csv
    :return: DataFrame containing WSI slide_id, slide_uuid and md5_checksum
    :rtype: pd.DataFrame
    """
    return pd.read_csv(WSI_INFO, index_col="slide_id")


def load_wsi_reports() -> pd.DataFrame:
    """
    Loads wsi_reports.csv
    :return: DataFrame containing WSI slide_id, slide_uuid and md5_checksum
    :rtype: pd.DataFrame
    """
    return pd.read_csv(WSI_REPORTS, index_col="slide_id")


def load_wsi(path: str, overwrite_on_error: bool = False) -> OpenSlide:
    """
    Loads a WSI using OpenSlide.

    :param path: Path to WSI
    :type path: str
    :return: The WSI instance as an OpenSlide object
    :rtype: OpenSlide
    """
    # Check args
    if not isinstance(path, str):
        raise TypeError(f"argument 'path' must be of type 'str', found {type(path)}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist")

    # We first check if OpenSlide can open it
    if OpenSlide.detect_format(filename=path) is None:
        # Sometimes OpenSlide cannot open a tif or tiff file, we use VIPS to repair the file
        # If overwrite_on_error = True, replaces the 'broken' file with a repaired version that
        # OpenSlide can open properly
        if path.endswith(".tif") or path.endswith(".tiff"):
            if overwrite_on_error:
                repair_tif(path)
                return OpenSlide(filename=path)
            else:
                repair_tif(path, dest_path=path + "_repaired.tiff")
                return OpenSlide(filename=path + "_repaired.tiff")

        # Unknown format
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

    # Check args
    if not isinstance(csv_path, str):
        raise TypeError(
            f"argument 'csv_path' must be of type 'str', found {type(csv_path)}"
        )
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"argument {csv_path} does not exist")

    df = pd.read_csv(csv_path).fillna("Unknown")
    df.drop_duplicates(inplace=True)
    return df

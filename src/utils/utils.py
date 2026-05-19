import os
import hashlib
import json
from typing import Iterable, Tuple

from config.config import MODEL_DICT, HASH_DICT

import numpy as np
import cv2
import pyvips

from huggingface_hub import hf_hub_download, snapshot_download


def check_md5(path: str, target_md5: str) -> bool:
    """
    Checks if the file's md5 corresponds to the correct md5 (target)

    :param path: Path to the WSI (must be absolute path)
    :param target_md5: MD5 Checksum to compare to (the correct one)
    :type path: str
    :type target_md5: MD5 Checksum to compare to (the correct one)
    :return: True if md5 are identical (not corrupted), false otherwise (corrupted)
    :rtype: bool
    """

    # Check args
    if not isinstance(path, str):
        raise TypeError(f"argument 'path' must be of type 'str', found {type(path)}")
    if not isinstance(target_md5, str):
        raise TypeError(
            f"argument 'target_md5' must be of type 'str', found {type(target_md5)}"
        )

    # In case we forgot to put '.svs' at end
    if not path.endswith(".svs"):
        path += ".svs"

    if not os.path.exists(path):
        raise ValueError(f"{path} file not found.")

    # Compute MD5
    with open(path, "rb") as f:
        computed_md5 = hashlib.file_digest(f, "md5").hexdigest()

    return computed_md5 == target_md5


# openslide.OpenSlide.detect_format('img.tif') is None
def repair_tif(file_path: str, dest_path: str = None) -> None:
    """
    OpenSlide sometimes does not correctly detect a pyramidal tiled TIFF, we repair the file using VIPS (and the API pyvips)
    so that OpenSlide can open it.

    :param file_path: Path to the .tif file
    :type file_path: str
    :param dest_path: Path to save the .tif file, if not given ,the original path_file will be replaced
    :type dest_path: str

    """

    img = pyvips.Image.new_from_file(file_path)
    img.tiffsave(
        file_path if dest_path is None else dest_path,
        tile=True,
        pyramid=True,
        compression="deflate",
        bigtiff=True if img.width * img.height * img.bands * 4 > 4 else False,
    )

    return


# Taken from CLAM and optimized
def isWhitePatch(patch: np.ndarray, white_threshold: int = 15) -> bool:
    """
    Checks if the given patch is a white patch.

    :param patch: The patch as a array
    :param white_threshold: Saturation threshold from which to consider that is a white patch (default 15)
    :type patch: np.ndarray
    :type white_threshold: int
    """
    # Convert to HSV on the fly and compute mean color
    return np.mean(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)) < white_threshold


# Taken from CLAM and optimized
def isBlackPatch(patch, black_threshold: int = 50) -> bool:
    """
    Checks if the given patch is a black patch.

    :param patch: The patch as a array
    :param black_threshold: Mean RGB Color threshold from which if the mean color is less, we consider it is a black patch(default 50)
    :type patch: np.ndarray
    :type black_threshold: int
    """
    return np.all(np.mean(patch, axis=(0, 1)) < black_threshold)


# Taken from CLAM and optimized
def check_in_holes(
    holes: Iterable[np.ndarray], point: Tuple[int, int], patch_size: int
) -> bool:
    """
    Checks if the point is inside a hole in the WSI.

    :param holes: Holes obtained via cv2
    :type holes: Iterable[np.ndarray]
    :param point: The point to check
    :type point: Tuple[int, int]
    :param patch_size: The patch size
    :type patch_size: int
    :return: True if the point is inside a hole, False otherwise
    :rtype: bool
    """
    for hole in holes:
        if (
            cv2.pointPolygonTest(
                hole, (point[0] + patch_size / 2, point[1] + patch_size / 2), False
            )
            > 0
        ):
            return True
    return False


# Taken from CLAM and optimized (isInContourV3_Easy)
def check_contour(contour: np.ndarray, point: np.ndarray, patch_size: int) -> bool:
    """
    Checks if a point is inside the given contour

    :param contour: The contour
    :type contour: np.ndarray
    :param point: Description
    :type point: np.ndarray
    :param patch_size: Patch size
    :type patch_size: int
    :return: True if point inside contour False otherwise
    :rtype: bool
    """

    shift = patch_size // 4
    center = (point[0] + patch_size // 2, point[1] + patch_size // 2)

    points = [
        (center[0] - shift, center[1] - shift),
        (center[0] + shift, center[1] + shift),
        (center[0] + shift, center[1] - shift),
        (center[0] - shift, center[1] + shift),
    ]

    for point in points:
        if (
            cv2.pointPolygonTest(contour, tuple(np.array(point).astype(float)), False)
            >= 0
        ):
            return True
    return False


def get_model_weight_memory(model) -> float:
    """
    Computes the total weight in GB in memory of a model. For Debug purposes

    :param model: The model
    :returns: The size in GB
    """
    return (
        sum([param.numel() * param.element_size() for param in model.parameters()])
        / 2**30
    )


def fix_state_dict(state_dict) -> dict:
    """
    Ok so, different versions of the timm (PyTorch Image Models) library name certain parameters.
    LayerScale parameter by KEEP is called weight and the ones is Virchow are called gamma, So I have to
    change the name so that the state_dict can actually load without throwing an error
    """

    new_state_dict = {}
    for key, value in state_dict.items():
        key = key.replace(".ls1.gamma", ".ls1.weight").replace(
            ".ls2.gamma", ".ls2.weight"
        )
        new_state_dict[key] = value

    return new_state_dict


def fix_dino_state_dict(state_dict) -> dict:
    """
    Changes the keys of the modified DINOv2 checkpoint, taken from HistGen official repo.
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if "backbone" in k:
            k = ".".join(k.split(".")[1:])
            new_state_dict[k] = v

    return new_state_dict


def get_histgen_annotation() -> str:
    """
    Downloads HistGen annotation and returns path where it is stored.
    Requires previous login to huggingface.

    :returns: Path to annotation
    :rtype: str
    """
    file_path = hf_hub_download(
        repo_id=MODEL_DICT["histgen"],
        filename="annotation712_update.json",
        repo_type="dataset",
        revision=HASH_DICT["histgen_dino"],
    )

    return file_path


def get_histgen_dino_weights() -> str:
    """
    Downloads HistGen DINOv2 weights and returns path where it is stored.
    Requires previous login to huggingface.

    :returns: Path to weights
    :rtype: str
    """
    file_path = hf_hub_download(
        repo_id=MODEL_DICT["histgen_dino"],
        filename="dinov2_cpath_v1.pth",
        repo_type="dataset",
        revision=HASH_DICT["histgen_dino"],
    )

    return file_path


def get_musk_tokenizer() -> str:
    """
    Downloads xiangjx/musk tokenizer, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    file_path = hf_hub_download(
        repo_id="xiangjx/musk",
        filename="tokenizer.spm",
        repo_type="model",
        revision=HASH_DICT["musk"],
    )

    return file_path


def get_wsi_llava_weights():
    """
    Downloads Lucas-yuc/wsi-llava-v1.5-7b-14 weights, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    file_path = snapshot_download(
        repo_id=MODEL_DICT["wsi_llava"], revision=HASH_DICT["wsi_llava"]
    )

    # If you download WSI_LLaVa weights, inside the file config.json, the field "mm_vision_tower" is set to /home/liangyuci/LLaVA-main/clip-vit-large-patch14-336"
    # which is unrecognized by transformers, we monkey patch that to redirect to openai/clip-vit-large-patch14-336 to avoid ValueError
    with open(
        "/root/.cache/huggingface/hub/models--Lucas-yuc--wsi-llava-v1.5-7b-14/snapshots/"
        + HASH_DICT["wsi_llava"]
        + "/config.json",
        "r",
    ) as f:
        data = json.load(f)

    data["mm_vision_tower"] = "openai/clip-vit-large-patch14-336"

    with open(
        "/root/.cache/huggingface/hub/models--Lucas-yuc--wsi-llava-v1.5-7b-14/snapshots/"
        + HASH_DICT["wsi_llava"]
        + "/config.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(data, f, indent=4)

    return file_path


def get_slide_grids(coords: np.ndarray, patch_stride: int) -> int:
    """
    Computes the parameter slide_ngrids for prov-gigapath so that RAM memory doesn't crash
    :param coords: Array of pixel coordinates (shape [N,2])
    :param patch_stride: The stride at which patches where extracted
    """
    # Start at 0,0
    coords_min = coords.min(axis=0)
    normalized_coords = coords - coords_min

    # Convert pixels to grid indices
    grid_coords = np.floor(normalized_coords / patch_stride)

    # 224 if max index is smaller than 224 to stay consistent with pre-training. (CenterCrop(224))
    return int(max(224, grid_coords.max().item() + 1))


def exclude_dimensions(data: np.ndarray, dims_to_remove: Iterable[int]) -> np.ndarray:
    """
    Removes specific dimensions from the embedding data

    :param data: np.ndarray of shape [N, D]
    :param dims_to_remove: List of dimensions to drop

    :type data: np.ndarray
    :type dims_to_remove: Iterable[int]

    :return: Reduced np.ndarray of shape [N, D - len(dims_to_remove)]
    """
    # FAISS needs the array to be contiguous in memory
    return np.ascontiguousarray(np.delete(data, dims_to_remove, axis=1))

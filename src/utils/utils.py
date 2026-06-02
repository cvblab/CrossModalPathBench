import os
import hashlib
import json
from typing import Iterable, Union

from config.config import MODEL_DICT, HASH_DICT

import numpy as np
import pyvips
import torch

from huggingface_hub import hf_hub_download, snapshot_download
from open_clip.factory import _MODEL_CONFIGS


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


def get_pathclip() -> str:
    """
    Downloads jamessyx/pathclip weights, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    file_path = hf_hub_download(
        repo_id=MODEL_DICT["pathclip"],
        filename="pathclip-base.pt",
        repo_type="model",
        revision=HASH_DICT["pathclip"],
    )

    return file_path


def get_biomedclip() -> str:
    """
    Downloads microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 weights, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    if "biomedclip" not in _MODEL_CONFIGS:
        # Configure BioMedCLIP to work as a local model first
        file_path = hf_hub_download(
            repo_id=MODEL_DICT["biomedclip"],
            filename="open_clip_config.json",
            repo_type="model",
            revision=HASH_DICT["biomedclip"],
        )

        with open(file_path, "r") as f:
            config = json.load(f)
            model_cfg = config["model_cfg"]

        _MODEL_CONFIGS["biomedclip"] = model_cfg

    file_path = hf_hub_download(
        repo_id=MODEL_DICT["biomedclip"],
        filename="open_clip_pytorch_model.bin",
        repo_type="model",
        revision=HASH_DICT["biomedclip"],
    )

    return file_path


def get_quiltnet() -> str:
    """
    Downloads wisdomik/QuiltNet-B-32, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    file_path = hf_hub_download(
        repo_id=MODEL_DICT["quiltnet"],
        filename="open_clip_pytorch_model.bin",
        repo_type="model",
        revision=HASH_DICT["quiltnet"],
    )

    return file_path


def get_pathor1() -> str:
    """
    Downloads WenchuanZhang/Patho-CLIP-L, and returns path where it is stored.
    Requires previous login to huggingface
    :returns: Path to weights
    :rtype: str
    """

    file_path = hf_hub_download(
        repo_id=MODEL_DICT["pathor1"],
        filename="Patho-CLIP-L.pt",
        repo_type="model",
        revision=HASH_DICT["pathor1"],
    )

    return file_path


def exclude_dimensions(
    data: Union[np.ndarray, torch.Tensor], dims_to_remove: Iterable[int]
) -> np.ndarray:
    """
    Removes specific dimensions from the embedding data

    :param data: np.ndarray of shape [N, D]
    :param dims_to_remove: List of dimensions to drop

    :type data: Union[np.ndarray, torch.Tensor]
    :type dims_to_remove: Iterable[int]

    :return: Reduced np.ndarray or torch.Tensor of shape [N, D - len(dims_to_remove)]
    """
    if isinstance(data, torch.Tensor):
        total_dims = data.shape[1]

        # Create a boolean mask of dimensions to keep
        # (Using a set makes the 'not in' lookup O(1) instead of O(N))
        dims_set = set(dims_to_remove)
        keep_dims = [d for d in range(total_dims) if d not in dims_set]

        # Slice the tensor and enforce memory contiguity via .contiguous()
        return data[:, keep_dims].contiguous()
    # FAISS needs the array to be contiguous in memory
    elif isinstance(data, np.ndarray):
        return np.ascontiguousarray(np.delete(data, dims_to_remove, axis=1))


def keep_dimensions(
    data: Union[np.ndarray, torch.Tensor], dims_to_keep: Iterable[int]
) -> np.ndarray:
    """
    Keeps specific dimensions from the embedding data and removes everything else

    :param data: np.ndarray of shape [N, D]
    :param dims_to_keep: List of dimensions to keep

    :type data: Union[np.ndarray, torch.Tensor]
    :type dims_to_keep: Iterable[int]

    :return: Reduced np.ndarray or torch.Tensor of shape [N, len(dims_to_keep)]
    """

    if isinstance(data, torch.Tensor):
        total_dims = data.shape[1]

        # Create a boolean mask of dimensions to keep
        dims_set = set(dims_to_keep)
        keep_dims = [d for d in range(total_dims) if d in dims_set]

        # Slice the tensor and enforce memory contiguity via .contiguous()
        return data[:, keep_dims].contiguous()
    # FAISS needs the array to be contiguous in memory
    elif isinstance(data, np.ndarray):
        return np.ascontiguousarray(data[:, dims_to_keep])

import os
import hashlib
import json
from typing import Iterable, Union, Optional

from config.config import MODEL_DICT, HASH_DICT

import numpy as np
import pyvips
import torch
from matplotlib.patches import Rectangle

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


def retain_dimensions(
    data: Union[np.ndarray, torch.Tensor], dims_to_keep: Iterable[int]
) -> np.ndarray:
    """
    Retain specific dimensions from the embedding data and removes everything else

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


def compute_overall_gain(
    baseline_conf_matrix: np.ndarray,
    ablated_conf_matrix: np.ndarray,
    class_names: list,
    title: str = "Ablation Performance Gain Heatmap",
    normalize: bool = True,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    Computes the delta confusion matrix (Ablated - Baseline) to show class performance shift.
    Plots a diverging heatmap where improvements are Blue, losses are Red, and zero change is White.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    # Cast to float to handle decimals safely during normalization
    b_cm = baseline_conf_matrix.astype(float)
    a_cm = ablated_conf_matrix.astype(float)

    if normalize:
        # Normalize baseline by dividing by true class sizes (row sums)
        row_sums_b = b_cm.sum(axis=1, keepdims=True)
        row_sums_b[row_sums_b == 0] = 1.0  # Prevent division by zero
        b_cm_norm = b_cm / row_sums_b

        # Normalize ablated
        row_sums_a = a_cm.sum(axis=1, keepdims=True)
        row_sums_a[row_sums_a == 0] = 1.0
        a_cm_norm = a_cm / row_sums_a

        gain_matrix = a_cm_norm - b_cm_norm
        cbar_label = "Recall Δ (Ablated - Baseline)"
    else:
        gain_matrix = a_cm - b_cm
        cbar_label = "Prediction Count Change"

    # Centered color limits around exactly 0
    max_abs = np.max(np.abs(gain_matrix))
    if max_abs == 0:
        max_abs = 1.0  # Fallback to avoid plotting errors

    plt.figure(figsize=(10, 8))

    # 'RdBu_r' cmap: Blue for performance drops, White for 0, Red for performance gains
    im = plt.imshow(
        gain_matrix, interpolation="nearest", cmap="RdBu_r", vmin=-max_abs, vmax=max_abs
    )
    plt.colorbar(im, label=cbar_label)

    # Label Axes
    tick_marks = np.arange(len(class_names))
    plt.xticks(
        tick_marks,
        class_names,
        rotation=45 if len(class_names) <= 15 else 90,
        ha="right",
        fontsize=7,
    )
    plt.yticks(tick_marks, class_names, fontsize=7)

    plt.title(title, fontsize=10, fontweight="bold", pad=15)
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    ax = plt.gca()

    if len(class_names) <= 15:
        # Annotate delta values in each grid cell
        for i in range(gain_matrix.shape[0]):
            for j in range(gain_matrix.shape[1]):
                val = gain_matrix[i, j]

                # Switch text color to keep labels legible over dark cell backgrounds
                color = "white" if np.abs(val) > (max_abs * 0.5) else "black"

                if normalize:
                    text_val = f"{val:+.2f}" if val != 0 else "0.00"
                else:
                    text_val = f"{int(val):+d}" if val != 0 else "0"

                plt.text(
                    j, i, text_val, ha="center", va="center", color=color, fontsize=7
                )

    # Highlight diagonal elements with custom line-width check
    for i in range(len(class_names)):
        rect = Rectangle(
            (i - 0.5, i - 0.5),  # Centered top-left of diagonal cell
            1.0,
            1.0,
            fill=False,
            edgecolor="black",
            lw=1 if len(class_names) <= 15 else 0.5,
        )
        ax.add_patch(rect)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()
    else:
        plt.show()

    return gain_matrix

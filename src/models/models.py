from typing import Tuple, Any

from config.config import MODEL_DICT
from config.config import KEEP_TRANSFORMS, WSI_LLAVA_TRANSFORMS
from LLaVA.llava.model.builder import load_pretrained_model

import numpy as np
import torch
from torch import Tensor
from torch.nn import Sequential
from torch.cuda import is_available as cuda_available
from transformers import AutoModel, AutoTokenizer


def get_vision_encoder_from(model_name: str, use_cuda: bool = True) -> AutoModel:
    """
    Returns only the vision encoder part of a given model

    :param model_name: The model name. Available ['keep']
    :type model_name: str
    :param to_cuda: Whether to put the model and tokenizer in cuda
    :type to_cuda: bool
    :return: The vision encoder
    :rtype: AutoModel
    """

    if not isinstance(model_name, str):
        raise TypeError(f"'model_name' must be a string, found {type(model_name)}")
    if not isinstance(use_cuda, bool):
        raise TypeError(f"'to_cuda' must be a boolean, found {type(use_cuda)}")

    if model_name == "keep":
        # Get model
        model = AutoModel.from_pretrained(
            MODEL_DICT[model_name], trust_remote_code=True
        )
        vision_encoder = Sequential(model.visual, model.visual_head, KEEPNormalize())

    if model_name == "wsi_llava":
        # No tokenizer
        _, vision_encoder = load_wsi_llava()
        vision_encoder = vision_encoder.get_vision_tower()

    # Put to device
    if cuda_available() and use_cuda:
        vision_encoder.to("cuda")

    # Enable evaluation in model
    vision_encoder.eval()
    return vision_encoder


def get_text_encoder_from(model_name: str, use_cuda: bool = True) -> AutoModel:
    """
    Returns only the vision encoder part of a given model

    :param model_name: The model name. Available ['keep']
    :type model_name: str
    :param to_cuda: Whether to put the model and tokenizer in cuda
    :type to_cuda: bool
    :return: The vision encoder
    :rtype: AutoModel
    """

    if not isinstance(model_name, str):
        raise TypeError(f"'model_name' must be a string, found {type(model_name)}")
    if not isinstance(use_cuda, bool):
        raise TypeError(f"'to_cuda' must be a boolean, found {type(use_cuda)}")

    # Get model
    model = AutoModel.from_pretrained(MODEL_DICT[model_name], trust_remote_code=True)

    if model_name == "keep":
        text_encoder = model.text

    if cuda_available() and use_cuda:
        text_encoder.to("cuda")

    text_encoder.eval()
    return text_encoder


def get_tokenizer(model_name: str) -> AutoTokenizer:
    """
    Returns tokenizer according to the model given.

    :param model: The model name. Available ['keep']
    :type model: str

    :return: The tokenizer
    :rtype: tuple
    """

    if not isinstance(model_name, str):
        raise TypeError(f"'model_name' must be a string, found {type(model_name)}")

    # Get tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DICT[model_name], trust_remote_code=True
    )

    return tokenizer


def get_keep_patch_embeddings(vision_encoder, patch: Tensor) -> np.ndarray:
    """
    Generates the patch embedding using the KEEP model.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder, we assume is a KEEP instance.
    :param patch: The patch, as a torch.Tensor
    :type patch: torch.Tensor
    :return: The embedding of patch computed by KEEP
    :rtype: np.ndarray
    """

    # TODO: Load image in C x H x W directly to avoid constant transpose
    return vision_encoder(KEEP_TRANSFORMS(patch.float().unsqueeze(0))).cpu().numpy()


def get_keep_report_embeddings(text_encoder, tokenized_report: str) -> np.ndarray:
    """
    Generates the report embedding using the KEEP model.
    The embedding is returned as a numpy array

    :param text_encoder: The text_encoder, we assume is a KEEP instance.
    :param report: The report, a string.
    :type report: str
    :return: The embedding of report computed by KEEP
    :rtype: np.ndarray
    """

    return text_encoder(tokenized_report).cpu().numpy()


def get_wsi_llava_patch_embeddings(vision_encoder, patch: Tensor) -> np.ndarray:
    """
    Generates the patch embedding using the WSI-LLaVa model.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder, we assume is a KEEP instance.
    :param patch: The patch, as a torch.Tensor
    :type patch: torch.Tensor
    :return: The embedding of patch computed by WSI-LLaVa
    :rtype: np.ndarray
    """

    # WSI-LLaVa needs patch to be a half (aka float16)
    return (
        vision_encoder(WSI_LLAVA_TRANSFORMS(patch).to(torch.float16).unsqueeze(0))
        .cpu()
        .numpy()
    )


def load_wsi_llava() -> Tuple[Any, Any]:
    """
    Loads WSI_LLaVa model

    :return: Returns the tokenizer and the model, respectively
    :rtype: Tuple[Any, Any]
    """
    tokenizer, wsi_llava, _, _ = load_pretrained_model(
        model_path=MODEL_DICT["wsi_llava"],
        model_base=None,
        model_name="wsi-llava-v1.5-7b-e1",  # this is fixed, even though we are loading Lucas-yuc/wsi-llava-v1.5-7b-14
        load_4bit=True,
        device_map="auto",
    )

    return tokenizer, wsi_llava


# Keep normalizes the vision features before returning the output, since we cant put a nn.functional in a Sequential
# We declare a equivalent module to that
class KEEPNormalize(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=-1)

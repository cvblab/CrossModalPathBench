import torch
from torch import Tensor
import numpy as np
from typing import Tuple

from config.config import TOKENIZER_MAX_LENGTH, MUSK_TOKENIZER_MAX_LENGTH

from musk import utils as musk_utils


def get_patch_embeddings(vision_encoder, patch: Tensor, device: str) -> np.ndarray:
    """
    Generates the patch embedding.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder
    :param patch: The patch, as a torch.Tensor
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patches.
    :rtype: np.ndarray
    """

    return vision_encoder(patch.to(device)).cpu().numpy()


def get_virchow_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str
) -> np.ndarray:
    """
    Generates the patch embeddings using virchow2
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder, we assume it's virchow2
    :param patch: The patch, as a torch.Tensor
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patches.
    :rtype: np.ndarray
    """

    # All this code is take from official Virchow2 repo
    embedding = vision_encoder(patch.to(device))

    class_token = embedding[:, 0]
    patch_tokens = embedding[:, 5:]

    # concatenate class token and average pool of patch tokens
    embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
    return embedding.cpu().numpy()


def get_musk_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str
) -> np.ndarray:
    """
    Generates the text embeddings using MUSK
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder, we assume it's MUSK
    :param patch: The patch (shape B x C x H x W)
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patches.
    :rtype: np.ndarray
    """

    # Taken from official MUSK repo
    embedding = vision_encoder(
        image=patch.to(device),
        with_head=True,
        out_norm=False,  # We want to keep the original embedding
        ms_aug=False,
        return_global=True,
    )[0]

    return embedding.cpu().numpy()


def get_gigapath_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str
) -> np.ndarray:
    """
    Generates the patch embedding using the prov-gigapath model.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder, we assume is a prov-gigapath vision tower instance.
    :param patch: The patch (shape B x C x H x W)
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patch computed by prov-gigapath
    :rtype: np.ndarray
    """
    return vision_encoder(patch.to(device)).cpu().numpy()


# -------------------------------=| Text Embeddings |=-------------------------------------


def get_keep_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the KEEP model.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor
    - attention_mask: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a KEEP instance.
    :param input_ids: The tokenized report.
    :param device: Device
    :type input_ids: torch.Tensor
    :type device: str
    :return: The embedding of report computed by KEEP
    :rtype: np.ndarray
    """
    return text_encoder(**kwargs).pooler_output.cpu().numpy()


def get_titan_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the TITAN model.
    The embedding is returned as a numpy array

    :param text_encoder: The text_encoder, we assume is a TITAN instance.

    **kwargs are:
    - input_ids: torch.Tensor

    :return: The embedding of report computed by TITAN
    :rtype: np.ndarray
    """

    input_ids = kwargs.pop("input_ids")
    input_ids = input_ids[:, :-1]  # CLS token
    embedding, _ = text_encoder(input_ids)

    return embedding.cpu().numpy()


def get_prism_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the PRISM model.
    The embedding is returned as a numpy array

    :param text_encoder: The text_encoder, we assume is a PRISM.text_decoder instance.
    :param input_ids: The tokenized report.
    :param patch_latents: Patch embeddings (shape B x 512 x 2560)
    :param device: Device

    **kwargs are:
    - input_ids: torch.Tensor
    - patch_latents: torch.Tensor

    :return: The embedding of report computed by PRISM
    :rtype: np.ndarray
    """
    input_ids, patch_latents = kwargs.pop("input_ids"), kwargs.pop("patch_latents")
    return (
        text_encoder(input_ids=input_ids, key_value_states=patch_latents).cpu().numpy()
    )


def get_musk_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embeddings using MUSK.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor
    - padding_mask: torch.Tensor

    :param text_encoder: The text_encoder, we assume it's MUSK
    :return: The embedding of text computed by MUSK.
    :rtype: np.ndarray
    """
    input_ids, padding_mask = kwargs.pop("input_ids"), kwargs.pop("padding_mask")

    # Taken from official MUSK repo
    embedding = text_encoder(
        text_description=input_ids,
        padding_mask=padding_mask,
        with_head=True,
        out_norm=False,  # We want to keep the original embedding
        ms_aug=False,
        return_global=True,
    )[1]

    return embedding.cpu().numpy()


def get_wsi_llava_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the WSI_LLaVa model.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a WSI_LLaVa instance.
    :return: The embedding of report computed by WSI_LLaVa
    :rtype: np.ndarray
    """
    return (
        text_encoder(**kwargs, output_hidden_states=True)
        .last_hidden_state[:, -1, :]
        .cpu()
        .numpy()
    )


# -------------------------------=| Slide Embeddings |=--------------------------------------
def get_titan_slide_embedding(
    vision_encoder,
    device: str,
    patch_embeddings: torch.Tensor,
    coords: torch.Tensor,
    patch_size_lv0: int,
) -> np.ndarray:
    """
    Computes slide embeddings with TITAN

    :param vision_encoder: The vision_encoder, we assume is a TITAN instance.
    :param device: Device
    :param patch_embeddings: The patches, extracted by CONCHv1.5 (shape N x 768)
    :param coords: The coordinates of each patch (shape N x 2)
    :param patch_size_lv0: int, patch size at level 0 (1024 if slide is 40x, 512 if slide is 20x)

    :type device: str
    :type patch_embeddings: torch.Tensor
    :type coords: torch.Tensor
    :type patch_size_lv0: int

    :return: The embedding of slide computed by TITAN
    :rtype: np.ndarray
    """
    # TODO: Change to autocast to float16
    # In theory, torch.unsqueeze(0) is unnecessary for TITAN
    patch_embeddings = patch_embeddings.to(device).unsqueeze(0)
    coords = coords.to(device).unsqueeze(0)

    slide_embedding = vision_encoder.encode_slide_from_patch_features(
        patch_embeddings, coords, patch_size_lv0
    )
    return slide_embedding.cpu().numpy()


def get_prism_slide_embedding(
    vision_encoder, device: str, patch_embeddings: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes slide embeddings with PRISM

    :param vision_encoder: The vision_encoder, we assume is a PRISM instance.
    :param device: Device
    :param patch_embeddings: The patches, extracted by Virchow2 (shape N x 2560)

    :type device: str
    :type patch_embeddings: torch.Tensor

    :return: The embedding of slide computed by PRISM, and the image latents, to extract a text embedding
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    patch_embeddings = patch_embeddings.to(device).unsqueeze(0)

    # vision_encoder = prism.image_resampler
    image_embedding, image_latents = vision_encoder(patch_embeddings)
    return image_embedding.cpu().numpy(), image_latents.cpu().numpy()


def get_gigapath_slide_embedding(
    vision_encoder, device: str, patch_embeddings: torch.Tensor, coords: np.ndarray
) -> np.ndarray:
    """
    Computes slide embeddings with prov-gigapath slide encoder

    :param vision_encoder: The vision_encoder, we assume is a prov-gigapath slide encoder instance.
    :param device: Device
    :param patch_embeddings: The patches, extracted by prov-gigapath patch encoder (shape N x 1536)

    :type device: str
    :type patch_embeddings: torch.Tensor

    :return: The embedding of slide computed by prov-gigapath slide encoder
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    patch_embeddings = patch_embeddings.to(device).to(torch.float16).unsqueeze(0)
    coords = torch.from_numpy(coords).long()

    slide_embedding = vision_encoder(patch_embeddings, coords)
    return slide_embedding[0].cpu().numpy()


# -------------------------------=| Tokenizing functions |=----------------------------------------
# All of them return dict so that text_embedding function can handle multiple parameters
def keep_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with KEEP's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype:dict[str, torch.Tensor]
    """

    return tokenizer(
        text,
        max_length=TOKENIZER_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)


def titan_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with TITAN's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer, here we assume is a PRISM's tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """

    return {"input_ids": tokenizer(text, context_length=512).to(device)}


def prism_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with PRISM's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer, here we assume is a PRISM's tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """
    text = [t + tokenizer.eos_token for t in [text]]

    text_tokenised = tokenizer(
        text=text,
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
        return_token_type_ids=False,
        return_attention_mask=False,
    )

    return {"input_ids": text_tokenised["input_ids"].to(device)}


def musk_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with MUSK's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer, here we assume is a MUSK's tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """
    input_ids, padding_mask = musk_utils.xlm_tokenizer(
        text, tokenizer, max_len=MUSK_TOKENIZER_MAX_LENGTH
    )
    return {
        "input_ids": torch.Tensor(input_ids).long().unsqueeze(0).to(device),
        "padding_mask": torch.Tensor(padding_mask).bool().unsqueeze(0).to(device),
    }


# TODO: change to tokenizer_image_token
def wsi_llava_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with WSI_LLaVa's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer, here we assume is a WSI_LLaVa's tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """

    inputs = tokenizer(text, return_tensors="pt").to(device)
    return inputs


def medgemma_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with MedGemma's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer, here we assume is a MedGemma's tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """

    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    return {"input_ids": input_ids}

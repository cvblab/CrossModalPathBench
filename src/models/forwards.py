import torch
from torch import Tensor
import numpy as np
from typing import Tuple

from config.config import TOKENIZER_MAX_LENGTH, MUSK_TOKENIZER_MAX_LENGTH

from musk import utils as musk_utils
from conch.open_clip_custom import tokenize as conch_v1_tokenize


@torch.no_grad
@torch.inference_mode
def get_patch_embeddings(
    vision_encoder, patch: Tensor, device: str, **kwargs
) -> np.ndarray:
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


@torch.no_grad
@torch.inference_mode
def get_plip_patch_embeddings(
    vision_encoder, patch: Tensor, device: str, **kwargs
) -> np.ndarray:
    """
    Generates the plip embedding.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder
    :param patch: The patch, as a torch.Tensor
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patches.
    :rtype: np.ndarray
    """
    patch = patch.to(device)
    return vision_encoder.get_image_features(patch).cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_clip_patch_embeddings(
    vision_encoder, patch: Tensor, device: str, **kwargs
) -> np.ndarray:
    """
    Generates patch embeddings from open_clip models (PathCLIP, BioMedCLIP, QuiltNet, PathoR1), since they share methods.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder
    :param patch: The patch, as a torch.Tensor
    :param device: Device
    :type patch: torch.Tensor
    :type device: str

    :return: The embedding of patches.
    :rtype: np.ndarray
    """
    patch = patch.to(device)
    return vision_encoder.encode_image(patch).cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_conchv1_patch_embeddings(vision_encoder, patch, device, **kwargs):
    """
    Generates the CONCHv1 patch embeddings.
    The embedding is returned as a numpy array

    :param vision_encoder: The vision_encoder
    :param patch: The patch, as a torch.Tensor
    :param device: Device
    :type patch: torch.Tensor
    :type device: str
    :return: The embedding of patches.
    :rtype: np.ndarray
    """

    patch = patch.to(device)
    return (
        vision_encoder.encode_image(patch, proj_contrast=True, normalize=True)
        .cpu()
        .numpy()
    )


@torch.no_grad
@torch.inference_mode
def get_virchow_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str, **kwargs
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

    # All this code is take from official Virchow repo
    embedding = vision_encoder(patch.to(device))

    class_token = embedding[:, 0]
    patch_tokens = embedding[:, 1:]

    # concatenate class token and average pool of patch tokens
    embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)

    return embedding.cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_musk_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str, **kwargs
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
    musk_retrieval = kwargs.get("musk_retrieval", False)

    # Taken from official MUSK repo
    embedding = vision_encoder(
        image=patch.to(device),
        with_head=musk_retrieval,
        out_norm=False,  # We want to keep the original embedding
        ms_aug=False,
        return_global=True,
    )[0]

    return embedding.cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_gigapath_patch_embeddings(
    vision_encoder, patch: torch.Tensor, device: str, **kwargs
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


@torch.no_grad
@torch.inference_mode
def get_keep_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the KEEP model.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor
    - attention_mask: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a KEEP instance.
    :param input_ids: The tokenized report.

    :type input_ids: torch.Tensor

    :return: The embedding of report computed by KEEP
    :rtype: np.ndarray
    """
    input_ids, attention_mask, token_type_ids = (
        kwargs.get("input_ids"),
        kwargs.get("attention_mask"),
        kwargs.get("token_type_ids"),
    )
    return (
        text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        .pooler_output.cpu()
        .numpy()
    )


@torch.no_grad
@torch.inference_mode
def get_plip_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the PLIP model.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor
    - attention_mask: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a PLIP instance.
    :param input_ids: The tokenized report.
    :param device: Device

    :type input_ids: torch.Tensor
    :type device: str
    :return: The embedding of the report computed by PLIP
    :rtype: np.ndarray
    """
    input_ids, attention_mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
    return (
        text_encoder.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask
        )
        .cpu()
        .numpy()
    )


@torch.no_grad
@torch.inference_mode
def get_clip_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding for open_clip models (PathCLIP, BioMedCLIP, QuiltNet, PathoR1), since they share methods
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a PLIP instance.
    :param input_ids: The tokenized report.
    :param device: Device

    :type input_ids: torch.Tensor
    :type device: str
    :return: The embedding of the report computed by PLIP
    :rtype: np.ndarray
    """
    input_ids = kwargs.get("input_ids")
    return text_encoder.encode_text(input_ids).cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_conchv1_text_embeddings(text_encoder, **kwargs):
    """
    Generates the text embedding using the CONCHv1 model.
    The embedding is returned as a numpy array

    **kwargs are:
    - input_ids: torch.Tensor

    :param text_encoder: The text_encoder, we assume is a KEEP instance.
    :param input_ids: The tokenized report.
    :type input_ids: torch.Tensor
    :return: The embedding of report computed by CONCHv1
    :rtype: np.ndarray
    """
    input_ids = kwargs.get("input_ids")
    return text_encoder.encode_text(input_ids).cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_titan_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the TITAN model. This embedding is already projected for cross-modal retrieval
    The embedding is returned as a numpy array

    :param text_encoder: The text_encoder, we assume is a TITAN instance.

    **kwargs are:
    - input_ids: torch.Tensor

    :return: The embedding of report computed by TITAN
    :rtype: np.ndarray
    """

    input_ids = kwargs.pop("input_ids")
    embedding = text_encoder.encode_text(input_ids=input_ids, normalize=True)

    return embedding.cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_prism_text_embeddings(text_encoder, **kwargs) -> np.ndarray:
    """
    Generates the text embedding using the PRISM model. This embeddings is already projected for cross-modal retrieval
    The embedding is returned as a numpy array

    :param text_encoder: The text_encoder, we assume is a PRISM instance.
    :param input_ids: The tokenized report.
    :param patch_embeddings: Patch embeddings extracted with VIRCHOW

    **kwargs are:
    - input_ids: torch.Tensor

    :return: The embedding of the report computed by PRISM
    :rtype: np.ndarray
    """
    input_ids = kwargs.get("input_ids")

    dummy_image_latents = torch.zeros((1, 1, 2560), device=text_encoder.device)
    dummy_mask = torch.ones((1, 1), device=text_encoder.device, dtype=torch.bool)
    # Pass through the text decoder
    decoder_out = text_encoder(
        input_ids=input_ids, tile_embeddings=dummy_image_latents, tile_mask=dummy_mask
    )

    # Project into the shared retrieval space
    report = text_encoder.text_to_latents(decoder_out["text_embedding"])

    return report.cpu().numpy()


@torch.no_grad
@torch.inference_mode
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


# -------------------------------=| Slide Embeddings |=--------------------------------------
@torch.no_grad
@torch.inference_mode
def get_titan_slide_embedding(
    vision_encoder,
    device: str,
    patch_embeddings: torch.Tensor,
    coords: torch.Tensor,
    patch_size_lv0: int,
) -> np.ndarray:
    """
    Computes slide embeddings with TITAN. \n
    WARNING: This returns the embeddings without the projection for cross-modal retrieval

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

    # In theory, torch.unsqueeze(0) is unnecessary for TITAN
    patch_embeddings = patch_embeddings.to(device).unsqueeze(0)
    coords = coords.to(device).unsqueeze(0)

    slide_embedding = vision_encoder.encode_slide_from_patch_features(
        patch_embeddings, coords, patch_size_lv0
    )

    return slide_embedding.cpu().numpy()


@torch.no_grad
@torch.inference_mode
def get_prism_slide_embedding(
    vision_encoder, device: str, patch_embeddings: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes slide embeddings with PRISM. \n
    WARNING: This returns the embedding without the project for cross-modal retrieval

    :param vision_encoder: The vision_encoder, we assume is a PRISM instance.
    :param device: Device
    :param patch_embeddings: The patches, extracted by Virchow2 (shape N x 2560)

    :type device: str
    :type patch_embeddings: torch.Tensor

    :return: The embedding of slide computed by PRISM, and the image latents, to extract a text embedding
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    patch_embeddings = patch_embeddings.to(device).unsqueeze(0)
    with torch.autocast("cuda", torch.float16):
        reprs = vision_encoder.slide_representations(patch_embeddings)[
            "image_embedding"
        ]

    return reprs.cpu().numpy()


@torch.no_grad
@torch.inference_mode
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
    :rtype: np.ndarray
    """
    patch_embeddings = patch_embeddings.to(device).to(torch.float16).unsqueeze(0)
    coords = torch.from_numpy(coords).long()

    slide_embedding = vision_encoder(patch_embeddings, coords)
    return slide_embedding[0].cpu().numpy()


# -------------------------------=| Tokenizing functions |=----------------------------------------
# All of them return dict so that text_embedding function can handle multiple parameters
@torch.no_grad
@torch.inference_mode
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


@torch.no_grad
@torch.inference_mode
def plip_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with PLIP's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """

    return tokenizer(
        text,
        max_length=77,  # PLIP has a hard-coded maximum context window of 77 tokens for its text encoder.
        truncation=True,
        return_tensors="pt",
    ).to(device)


@torch.no_grad
@torch.inference_mode
def clip_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text for open_clip models (PathCLIP, BioMedCLIP, QuiltNet, PathoR1), since they share methods

    :param text: The text to tokenize
    :param tokenizer: The tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype: dict[str, torch.Tensor]
    """

    return {
        "input_ids": tokenizer(
            text,
        ).to(device)
    }


@torch.no_grad
@torch.inference_mode
def conchv1_tokenize(text: str, tokenizer, device: str) -> dict[str, torch.Tensor]:
    """
    Tokenizes a text with CONCHv1's tokenizer.

    :param text: The text to tokenize
    :param tokenizer: The tokenizer
    :param device: Device
    :type text: str
    :type device: str

    :return: tokenized_text
    :rtype:dict[str, torch.Tensor]
    """

    return {
        "input_ids": conch_v1_tokenize(texts=[text], tokenizer=tokenizer).to(device)
    }


@torch.no_grad
@torch.inference_mode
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

    return {"input_ids": tokenizer(text, context_length=2048).to(device)}


@torch.no_grad
@torch.inference_mode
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
    tokenized_text = tokenizer.tokenize([text]).to(device)
    return {"input_ids": tokenized_text}


@torch.no_grad
@torch.inference_mode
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


# ---------------------=| Retrieval |=---------------------------
def get_retrieval_titan_slide_embedding(
    vision_encoder, slide_embedding: torch.Tensor, device: str
) -> np.ndarray:
    """
    Computes and returns TITAN slide embeddings for cross-modal retrieval

    :param: vision_encoder: TITAN model
    :param slide_embeddings: Slide embedding of titan, computed by get_titan_slide_embedding
    :param device: device

    :type slide_embeddings: torch.Tensor
    :type device: str
    """
    slide_embedding = slide_embedding.float().to(device).unsqueeze(0)

    # Pass slide embedding through retrieval head
    slide_embedding = slide_embedding @ vision_encoder.vision_encoder.proj
    slide_embedding = torch.nn.functional.normalize(slide_embedding, dim=-1)

    return slide_embedding.squeeze(0).cpu().numpy()


def get_retrieval_prism_slide_embedding(
    vision_encoder, slide_embedding: torch.Tensor, device: str
) -> np.ndarray:
    """
    Computes and returns PRISM slide embeddings for cross-modal retrieval

    :param: vision_encoder: PRISM model
    :param slide_embeddings: Slide embedding of PRISM, computed by get_prism_slide_embedding
    :param device: device

    :type slide_embeddings: torch.Tensor
    :type device: str
    """
    slide_embedding = slide_embedding.to(device)
    slide_embedding = vision_encoder.img_to_latents(slide_embedding)

    return slide_embedding.cpu().numpy()

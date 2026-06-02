import sys
from pathlib import Path
import numpy as np

# Adjust path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.models import load_model, load_gigapath_slide
import src.models.forwards as model_forwards


import pytest
import torch
from torch.cuda import is_available as cuda_available

INPUT_SHAPES = {
    "keep": (1, 3, 224, 224),
    "virchow": (1, 3, 224, 224),
    "plip": (1, 3, 224, 224),
    "pathclip": (1, 3, 224, 224),
    "biomedclip": (1, 3, 224, 224),
    "quiltnet": (1, 3, 224, 224),
    "pathor1": (1, 3, 224, 224),
    "conchv1": (1, 3, 448, 448),
    "conchv1_5": (1, 3, 448, 448),
    "gigapath_patch": (1, 3, 224, 224),
    "histgen_dino": (1, 3, 224, 224),
    "titan": (1, 768),
    "prism": (1, 2560),
    "gigapath_slide": (1, 1536),
    "musk": (1, 3, 384, 384),
}

VISION_OUTPUT_SHAPES = {
    "keep": (1, 768),
    "virchow": (1, 2560),
    "plip": (1, 512),
    "pathclip": (1, 512),
    "biomedclip": (1, 512),
    "quiltnet": (1, 512),
    "pathor1": (1, 512),
    "conchv1": (1, 512),
    "conchv1_5": (1, 768),
    "gigapath_patch": (1, 1536),
    "histgen_dino": (1, 1024),
    "titan": (1, 768),
    "prism": (1, 1280),
    "gigapath_slide": (1, 576, 768),
    "musk": (1, 1024),
}

TEXT_OUTPUT_SHAPES = {
    "keep": (1, 768),
    "plip": (1, 512),
    "pathclip": (1, 512),
    "biomedclip": (1, 512),
    "quiltnet": (1, 512),
    "pathor1": (1, 512),
    "conchv1": (1, 512),
    "titan": (1, 768),
    "prism": (1, 5120),
    "musk": (1, 1024),
    "wsi_llava": (1, 4096),
}

RETRIEVAL_OUTPUT_SHAPES = {"titan": (1, 768), "prism": (1, 5120)}


@pytest.mark.parametrize("model_name", list(INPUT_SHAPES.keys()))
@torch.no_grad
def test_model(model_name):
    try:
        random_patch = torch.randn(INPUT_SHAPES[model_name])
    except Exception:
        pass

    device = "cuda:0" if cuda_available() else "cpu"

    if model_name == "gigapath_patch":
        pytest.mark.skip
    if model_name == "gigapath_slide":
        vision_encoder = load_gigapath_slide(256, device)
        text_encoder, tokenizer = None, None

        vision_output = model_forwards.get_gigapath_slide_embedding(
            vision_encoder, device, random_patch, np.array([256, 256])
        )

    else:
        vision_encoder, _, text_encoder, tokenizer = load_model(model_name, device)

    if model_name == "keep":
        vision_output = model_forwards.get_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_keep_text_embeddings(
            text_encoder, **model_forwards.keep_tokenize("Test text", tokenizer, device)
        )

    elif model_name == "virchow":
        vision_output = model_forwards.get_virchow_patch_embeddings(
            vision_encoder, random_patch, device
        )

    elif model_name == "plip":
        vision_output = model_forwards.get_plip_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_plip_text_embeddings(
            text_encoder, **model_forwards.plip_tokenize("Test text", tokenizer, device)
        )

    elif (
        model_name == "pathclip"
        or model_name == "biomedclip"
        or model_name == "quiltnet"
        or model_name == "pathor1"
    ):
        vision_output = model_forwards.get_clip_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_clip_text_embeddings(
            text_encoder, **model_forwards.clip_tokenize("Test text", tokenizer, device)
        )

    elif model_name == "conchv1":
        vision_output = model_forwards.get_conchv1_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_conchv1_text_embeddings(
            text_encoder,
            **model_forwards.conchv1_tokenize("Test text", tokenizer, device),
        )

    elif model_name == "conchv1_5":
        vision_output = model_forwards.get_patch_embeddings(
            vision_encoder, random_patch, device
        )

    elif model_name == "gigapath_patch":
        vision_output = model_forwards.get_gigapath_patch_embeddings(
            vision_encoder, random_patch, device
        )

    elif model_name == "histgen_dino":
        vision_output = model_forwards.get_patch_embeddings(
            vision_encoder, random_patch, device
        )

    elif model_name == "titan":
        vision_output = model_forwards.get_titan_slide_embedding(
            vision_encoder,
            "cuda",
            torch.cat([random_patch, random_patch]),
            torch.Tensor([[0, 0], [0, 256]]).long(),
            256,
        )

        vision_output_retrieval = model_forwards.get_retrieval_titan_slide_embedding(
            vision_encoder, torch.from_numpy(vision_output), device
        )

        assert vision_output_retrieval.shape == RETRIEVAL_OUTPUT_SHAPES[model_name]

        text_output = model_forwards.get_titan_text_embeddings(
            text_encoder,
            **model_forwards.titan_tokenize("Test text", tokenizer, device),
        )

    elif model_name == "prism":
        vision_output = model_forwards.get_prism_slide_embedding(
            vision_encoder, device, random_patch
        )

        vision_output_retrieval = model_forwards.get_retrieval_prism_slide_embedding(
            vision_encoder, torch.from_numpy(vision_output), device
        )

        assert vision_output_retrieval.shape == RETRIEVAL_OUTPUT_SHAPES[model_name]

        input_ids = model_forwards.prism_tokenize("Test text", tokenizer, device)
        text_output = model_forwards.get_prism_text_embeddings(
            text_encoder, **input_ids, device=device
        )

    elif model_name == "musk":
        vision_output = model_forwards.get_musk_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_musk_text_embeddings(
            text_encoder, **model_forwards.musk_tokenize("Test text", tokenizer, device)
        )

    # Assert the output shape is correct
    if vision_encoder is not None:
        assert vision_output.shape == VISION_OUTPUT_SHAPES[model_name]

    if text_encoder is not None:
        assert text_output.shape == TEXT_OUTPUT_SHAPES[model_name]

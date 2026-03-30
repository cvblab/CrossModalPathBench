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
    "conch": (1, 3, 224, 224),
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
    "conch": (1, 768),
    "gigapath_patch": (1, 1536),
    "histgen_dino": (1, 1024),
    "titan": (1, 768),
    "prism": (1, 5120),
    "gigapath_slide": (1, 576, 768),
    "musk": (1, 1024),
}

TEXT_OUTPUT_SHAPES = {
    "keep": (1, 768),
    "titan": (1, 768),
    "prism": (1, 5120),
    "musk": (1, 1024),
    "wsi_llava": (1, 4096),
}


@pytest.mark.parametrize(
    "model_name",
    list(INPUT_SHAPES.keys()) + ["wsi_llava"],
)
@torch.no_grad
def test_model(model_name):
    try:
        random_patch = torch.randn(INPUT_SHAPES[model_name])
    except Exception:
        pass

    device = "cuda:0" if cuda_available() else "cpu"

    if model_name == "gigapath_slide":
        vision_encoder = load_gigapath_slide(np.array([256, 256]), 256, device)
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

    elif model_name == "conch":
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
        text_output = model_forwards.get_titan_text_embeddings(
            text_encoder,
            **model_forwards.titan_tokenize("Test text", tokenizer, device),
        )

    elif model_name == "prism":
        vision_output, _ = model_forwards.get_prism_slide_embedding(
            vision_encoder, device, random_patch
        )

        input_ids = model_forwards.prism_tokenize("Test text", tokenizer, device)[
            "input_ids"
        ]
        text_output = model_forwards.get_prism_text_embeddings(
            text_encoder,
            **{
                "input_ids": input_ids,
                "patch_latents": torch.randn((1, 512, 1280)).to(device),
            },
        )

    elif model_name == "musk":
        vision_output = model_forwards.get_musk_patch_embeddings(
            vision_encoder, random_patch, device
        )
        text_output = model_forwards.get_musk_text_embeddings(
            text_encoder, **model_forwards.musk_tokenize("Test text", tokenizer, device)
        )

    elif model_name == "wsi_llava":
        vision_encoder, _, text_encoder, tokenizer = load_model(model_name, device)

        text_output = model_forwards.get_wsi_llava_text_embeddings(
            text_encoder,
            **model_forwards.wsi_llava_tokenize("Test text", tokenizer, device),
        )

    # Assert the output shape is correct
    if vision_encoder is not None:
        assert vision_output.shape == VISION_OUTPUT_SHAPES[model_name]

    if text_encoder is not None:
        assert text_output.shape == TEXT_OUTPUT_SHAPES[model_name]

from typing import Tuple, Any
import logging

from config.config import (
    MODEL_DICT,
    HASH_DICT,
    VIRCHOW_HASH,
    GIGAPATH_REFERENCE,
    GIGAPATH_HASH,
    WSI_LLAVA_TRANSFORMS,
    HISTGEN_DINO_TRANSFORMS,
)
from config.config import (
    KEEP_TRANSFORMS,
    PLIP_TRANSFORMS,
    PATHCLIP_TRANSFORMS,
    BIOMEDCLIP_TRANSFORMS,
    QUILTNET_TRANSFORMS,
    PATHOR1_TRANSFORMS,
    VIRCHOW_TRANSFORMS,
    CONCHV1_TRANSFORMS,
    CONCHV1_5_TRANSFORMS,
    GIGAPATH_TRANSFORMS,
    MUSK_TRANSFORMS,
    HISTGEN_PATH,
)
import src.utils.utils as utils
from llava.model.builder import load_pretrained_model
from HistGen.dinov2.vision_transformer import DinoVisionTransformer
from HistGen.dinov2.layers import MemEffAttention, NestedTensorBlock as Block
from HistGen.models.histgen_model import HistGenModel
from HistGen.modules.tokenizers import MedicalReportTokenizer

from functools import partial

import torch
from torch.nn import Sequential
from transformers import (
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    AutoProcessor,
    AutoModelForImageTextToText,
)
from torchvision.transforms import transforms

import open_clip

import timm
from timm.layers import SwiGLUPacked

from transformers import XLMRobertaTokenizer
from transformers import CLIPModel, CLIPProcessor

from gigapath import slide_encoder as gigapath_slide_encoder

from conch.open_clip_custom import create_model_from_pretrained
from conch.open_clip_custom import get_tokenizer as conch_get_tokenizer

from musk import utils as musk_utils
from musk import modeling  # noqa


def load_wsi_llava(device: str) -> Tuple[Any, Any, Any, Any]:
    """
    Loads WSI_LLaVa model

    :return: Returns the vision_encoder, image transforms, text_encoder and tokenizer, respectively
    :rtype: Tuple[Any, Any, Any]
    """
    wsi_llava_tokenizer, wsi_llava, _, context_length = load_pretrained_model(
        model_path=utils.get_wsi_llava_weights(),
        model_base=None,
        load_4bit=False,
        model_name="wsi-llava-v1.5-7b-14",
        device_map=device,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        ),
    )

    return wsi_llava_tokenizer, wsi_llava


def load_gigapath_slide(patch_stride: int, device: str) -> Any:
    """
    Loads gigapath slide encoder model

    :param patch_stride: Stride at which the patches have been extracted
    :param device: Device

    :type patch_stride: int
    :type device: str

    :return: Returns the vision_encoder
    :rtype: Any
    """

    vision_encoder = (
        gigapath_slide_encoder.create_model(
            GIGAPATH_REFERENCE,
            "gigapath_slide_enc12l768d",
            1536,
            slide_ngrids=1000,
            tile_size=patch_stride,
            global_pool=True,
            revision=HASH_DICT["gigapath_slide"],
        )
        .to(torch.float16)
        .to(device)
    )

    vision_encoder.eval()
    return vision_encoder


def load_model(model_name: str, device: str) -> Tuple[Any, transforms, Any, Any]:
    """
    Loads a model depending on its name, puts it into the specified device and sets to eval mode

    :param model_name: The model to load
    :param device: Device to map the model into
    :type model_name: str
    :type device: str

    returns: The vision encoder, image transforms, text encoder and tokenizer, respectively
    """

    # First, check if model exists
    try:
        MODEL_DICT[model_name]
    except KeyError as ke:
        logging.exception(f"Model '{model_name}' not found - {ke}")
    except Exception as e:
        logging.error(
            f"Unexpected error when checking if model '{model_name}'  exists - {e}"
        )

    if model_name == "keep":
        # Load whole model
        keep = AutoModel.from_pretrained(
            MODEL_DICT[model_name],
            trust_remote_code=True,
            revision=HASH_DICT[model_name],
        )

        # Vision part
        vision_encoder = Sequential(keep.visual, keep.visual_head)
        img_transforms = KEEP_TRANSFORMS

        # Text part
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DICT[model_name],
            trust_remote_code=True,
            revision=HASH_DICT[model_name],
        )
        text_encoder = keep.text

    elif model_name == "plip":
        vision_encoder = CLIPModel.from_pretrained(
            MODEL_DICT[model_name], revision=HASH_DICT[model_name]
        )
        img_transforms = PLIP_TRANSFORMS

        # Copy reference since vision_encoder variable is used for both img and text embeddings
        text_encoder = vision_encoder
        tokenizer = CLIPProcessor.from_pretrained(
            MODEL_DICT[model_name], revision=HASH_DICT[model_name]
        )

    elif model_name == "pathclip":
        vision_encoder, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained=utils.get_pathclip(), force_quick_gelu=True
        )
        img_transforms = PATHCLIP_TRANSFORMS

        text_encoder = vision_encoder
        tokenizer = open_clip.get_tokenizer("ViT-B-16")

    elif model_name == "biomedclip":
        vision_encoder, _ = open_clip.create_model_from_pretrained(
            model_name, pretrained=utils.get_biomedclip()
        )
        img_transforms = BIOMEDCLIP_TRANSFORMS

        text_encoder = vision_encoder
        tokenizer = open_clip.get_tokenizer(model_name)

    elif model_name == "quiltnet":
        vision_encoder, _ = open_clip.create_model_from_pretrained(
            "ViT-B-32", pretrained=utils.get_quiltnet()
        )
        img_transforms = QUILTNET_TRANSFORMS

        text_encoder = vision_encoder
        tokenizer = open_clip.get_tokenizer("ViT-B-32")

    elif model_name == "pathor1":
        vision_encoder, _ = open_clip.create_model_from_pretrained(
            "ViT-L-14", pretrained=utils.get_pathor1()
        )
        img_transforms = PATHOR1_TRANSFORMS

        text_encoder = vision_encoder
        tokenizer = open_clip.get_tokenizer("ViT-L-14")

    elif model_name == "conchv1":
        vision_encoder, _ = create_model_from_pretrained(
            "conch_ViT-B-16", MODEL_DICT[model_name]
        )
        img_transforms = CONCHV1_TRANSFORMS

        text_encoder = vision_encoder
        tokenizer = conch_get_tokenizer()

    elif model_name == "conchv1_5":
        # Load whole model (the reference here is to load TITAN, which implements the return_conch() function)
        conch = AutoModel.from_pretrained(
            MODEL_DICT[model_name],
            trust_remote_code=True,
            revision=HASH_DICT[model_name],
        )

        vision_encoder, _ = conch.return_conch()
        img_transforms = CONCHV1_5_TRANSFORMS

        # CONCHv1.5 does not have text encoder
        text_encoder, tokenizer = None, None

    elif model_name == "virchow":
        # There a conflict between the keys of KEEP and Virchow, if there is one, we fix the state_dict of Virchow
        try:
            vision_encoder = timm.create_model(
                MODEL_DICT[model_name],
                pretrained=True,
                mlp_layer=SwiGLUPacked,
                act_layer=torch.nn.SiLU,
            )
        except Exception:
            # Create Virchow, without the loaded weights
            vision_encoder = timm.create_model(
                MODEL_DICT[model_name],
                pretrained=False,
                mlp_layer=SwiGLUPacked,
                act_layer=torch.nn.SiLU,
            )

            # Get the state_dict and fix it
            state_dict = timm.models.load_state_dict_from_hf(
                f"paige-ai/Virchow@{VIRCHOW_HASH}"
            )
            vision_encoder.load_state_dict(
                utils.fix_state_dict(state_dict), strict=True
            )

        img_transforms = VIRCHOW_TRANSFORMS

        # Virchow does not have text encoder
        text_encoder, tokenizer = None, None

    elif model_name == "gigapath_patch":
        vision_encoder = timm.create_model(MODEL_DICT[model_name], pretrained=False)
        # Get the state_dict and fix it
        state_dict = timm.models.load_state_dict_from_hf(
            f"prov-gigapath/prov-gigapath@{GIGAPATH_HASH}"
        )

        # Don't fix state_dict if keys are already 'gamma'
        try:
            vision_encoder.load_state_dict(
                utils.fix_state_dict(state_dict), strict=True
            )
        except Exception:
            vision_encoder.load_state_dict(state_dict, strict=True)

        img_transforms = GIGAPATH_TRANSFORMS
        text_encoder, tokenizer = None, None

    elif model_name == "histgen_dino":
        vision_encoder = DinoVisionTransformer(
            patch_size=14,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4,
            block_fn=partial(Block, attn_class=MemEffAttention),
            img_size=224,
            init_values=1.0e-05,
            ffn_layer="swiglufused",
            block_chunks=4,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
        )

        # Get weights and fix the keys
        state_dict = torch.load(utils.get_histgen_dino_weights(), weights_only=True)[
            "teacher"
        ]
        state_dict = utils.fix_dino_state_dict(state_dict)

        vision_encoder.load_state_dict(state_dict, strict=True)

        img_transforms = HISTGEN_DINO_TRANSFORMS
        text_encoder, tokenizer = None, None

    elif model_name == "histgen":
        vision_encoder, img_transforms = None, None

        tokenizer = MedicalReportTokenizer(
            ann_path=utils.get_histgen_annotation(),
            threshold=10,
            dataset_name="wsi_report",
        )
        text_encoder = HistGenModel(tokenizer=tokenizer)

        # Load the Weights
        # TODO: Change to hf_download -> unzip and delete one of the checkpoint
        checkpoint = torch.load(HISTGEN_PATH, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
        text_encoder.load_state_dict(checkpoint, strict=True)

    elif model_name == "musk":
        vision_encoder = timm.create_model("musk_large_patch16_384")
        musk_utils.load_model_and_may_interpolate(
            vision_encoder, "model|module", "", revision=HASH_DICT[model_name]
        )
        img_transforms = MUSK_TRANSFORMS

        # Text part
        tokenizer = XLMRobertaTokenizer(utils.get_musk_tokenizer())

        # MUSK's forward() is used for both text and images, so we just copy the reference to the model
        text_encoder = vision_encoder

    elif model_name == "titan":
        # We will call encode_slide_from_patch_features to get slide_embedding
        vision_encoder = AutoModel.from_pretrained(
            MODEL_DICT[model_name],
            trust_remote_code=True,
            revision=HASH_DICT[model_name],
        )

        # TITAN uses CONCH embeddings, in the main pipeline TITAN is treated as a special case
        img_transforms = None

        # Like with MUSK, copy the reference, TITAN, implements method to get text embeddings
        text_encoder = vision_encoder
        tokenizer = text_encoder.text_encoder.tokenizer

    elif model_name == "prism":
        vision_encoder = AutoModel.from_pretrained(
            MODEL_DICT[model_name],
            trust_remote_code=True,
            revision=HASH_DICT[model_name],
        )

        # PRISM uses Virchow embeddings, in the main pipeline PRISM is treated as a special case
        img_transforms = None

        # Copy references
        tokenizer = vision_encoder
        text_encoder = vision_encoder

    # Gigapath slide is a special case, which is handled at pipeline.py
    elif model_name == "gigapath_slide":
        vision_encoder, img_transforms, text_encoder, tokenizer = None, None, None, None

    # WSI LLaVa is loaded differently
    elif model_name == "wsi_llava":
        tokenizer, text_encoder = load_wsi_llava(device)

        vision_encoder = None
        img_transforms = WSI_LLAVA_TRANSFORMS

    elif model_name == "medgemma":
        tokenizer = AutoProcessor.from_pretrained(
            MODEL_DICT[model_name],
            revision=HASH_DICT[model_name],
            use_fast=True,
            dtype=torch.bfloat16,
            device_map="auto",
            offload_buffers=True,
        )
        text_encoder = AutoModelForImageTextToText.from_pretrained(
            MODEL_DICT[model_name],
            revision=HASH_DICT[model_name],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            offload_buffers=True,
        )

        vision_encoder, img_transforms = None, None

    # Move to device and set to eval mode
    if vision_encoder is not None:
        vision_encoder.to(device)
        vision_encoder.eval()

    if text_encoder is not None:
        text_encoder.to(device)
        text_encoder.eval()

    return vision_encoder, img_transforms, text_encoder, tokenizer


# Mean pooling for a single global vector
class MeanPooling(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x):
        return x.mean(dim=1)

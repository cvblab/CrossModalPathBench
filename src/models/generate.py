from config.config import WSI_LLAVA_PROMPT
from llava_mod.conversation import conv_templates
from llava_mod.mm_utils import tokenizer_image_token
from llava_mod.constants import IMAGE_TOKEN_INDEX

import torch
import torch.nn.functional as F


@torch.no_grad
@torch.inference_mode
def generate_histgen_report(
    histgen, histgen_tokenizer, image_embeddings: torch.Tensor, device: str, **kwargs
) -> str:
    """
    Generates and returns a report from HistGen
    :param histgen: The model HistGen (in eval model)
    :param histgen_tokenizer: The tokenizer of HistGen
    :param image_embeddings: Image embeddings, a tensor of shape [num_patches, 1024] extracted via HistGen's DINOv2
    :param device: Device

    :type image_embeddings: torch.Tensor
    :type device: str
    """
    image_embeddings = image_embeddings.to(device).unsqueeze(0)
    output = histgen(image_embeddings, mode="sample").cpu().numpy()

    report = histgen_tokenizer.decode_batch(output)
    return report


@torch.no_grad
@torch.inference_mode
def generate_wsi_llava_report(
    wsi_llava,
    wsi_llava_tokenizer,
    image_embeddings: torch.Tensor,
    device: str,
    **kwargs,
):
    """
    :param image_embeddings: Embeddings extracted with gigapath slide encoder. Shape [576, 768].
    """

    # Get kwargs
    prompt_text = kwargs.get("prompt_text", WSI_LLAVA_PROMPT)
    max_new_tokens = kwargs.get("max_new_tokens", 512)
    temperature = kwargs.get("temperature", 0.2)

    # Standard template for LLaVa
    conv = conv_templates["vicuna_v1"].copy()

    # Add image token placeholder and make conversation
    question = f"<image>\n{prompt_text}"
    conv.append_message(conv.roles[0], question)  # Human
    conv.append_message(conv.roles[1], None)  # Assistant
    full_prompt = conv.get_prompt()

    # Tokenize with image
    input_ids = (
        tokenizer_image_token(
            full_prompt, wsi_llava_tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )
        .unsqueeze(0)
        .to(device)
    )

    # From WSI-LLaVa's repo they say the get the embeddings from prov-gigapath (shape [576,768]) and then pad with zeroes until it gets to [576, 1024]
    image_embeddings = F.pad(image_embeddings, (0, 256), "constant", 0)
    image_embeddings = image_embeddings.to(device).to(torch.float16)

    # Generate
    output_ids = wsi_llava.generate(
        input_ids,
        images=image_embeddings,
        image_sizes=None,
        do_sample=True,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )

    return wsi_llava_tokenizer.batch_decode(output_ids, skip_special_tokens=True)[
        0
    ].strip()

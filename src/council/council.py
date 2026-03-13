import sys
from pathlib import Path
import os

sys.path.append(str(Path(os.getcwd()).parent.parent))

from src.models.models import load_wsi_llava

import torch


class MedCouncil:
    def __init__(self, use_cuda: bool = True, **kwargs):

        self.device = "cuda" if use_cuda else "cpu"

        # --------=| WSI LlaVa attributes |=----------------
        self.wsi_llava_tokenizer, self.wsi_llava = load_wsi_llava()
        self.wsi_llava_pool_regions = kwargs.pop("wsi_llava_pool_regions", 8)
        self.wsi_llava_max_new_tokens = kwargs.pop("wsi_llava_max_new_tokens", 1024)
        self.wsi_llava_temperature = kwargs.pop("wsi_llava_temperature", 0.2)

        return

    # TODO: Change for generate_wsi_llava_report
    def generate_wsi_report(
        wsi_llava, wsi_llava_tokenizer, projected_wsi_embeds, prompt_text
    ):
        # Format for Vicuna/LLaVA
        # Using the standard prompt template
        prompt_without_img = f"USER: {prompt_text}\nASSISTANT:"

        # 2. Tokenize
        # Ensure we include the BOS token (usually default)
        input_res = wsi_llava_tokenizer(prompt_without_img, return_tensors="pt")
        text_ids = input_res.input_ids.to("cuda:0")

        with torch.no_grad():
            # Get text embeddings
            text_embeds = wsi_llava.get_model().embed_tokens(text_ids)

        # Concatenate [WSI + Text]
        inputs_embeds = torch.cat([projected_wsi_embeds, text_embeds], dim=1)

        # Attention Mask must match the total length
        attention_mask = torch.ones(
            inputs_embeds.shape[:2], device="cuda:0", dtype=torch.long
        )

        # Generate - Bypassing the LLaVA NotImplementedError
        # We call the base class (LlamaForCausalLM/PreTrainedModel) generate method
        output_ids = super(type(wsi_llava), wsi_llava).generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.1,
            pad_token_id=wsi_llava_tokenizer.pad_token_id,
            eos_token_id=wsi_llava_tokenizer.eos_token_id,
        )

        return wsi_llava_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def generate_wsi_llava_report(
        self, prompt: str, patch_embeddings: torch.Tensor
    ) -> str:
        """
        Generates a report using WSI_LLaVa

        :param prompt: The prompt for WSI LLaVa
        :param patch_embeddings: Patch embeddings of a WSI obtained via the vision tower of WSI_LLaVa: shape = (num_patches, 576, 1024)
        :type patch_embeddings: torch.Tensor
        :type prompt: str
        :returns: The report
        :rtype: str
        """

        # TODO: Pack region extraction into parameterized function in utils.py

        patches_per_region = len(patch_embeddings) // self.wsi_llava_pool_regions

        regional_features = []
        for r in range(self.wsi_llava_pool_regions):
            # Get start and end index slice of patches
            start = r * patches_per_region
            end = (
                (r + 1) * patches_per_region
                if r != self.wsi_llava_pool_regions - 1
                else len(patch_embeddings)
            )

            # Pool each region separately (Max pooling is usually better for 'finding' the tumor)
            region_slice = patch_embeddings[start:end]
            pooled_region, _ = torch.max(region_slice, dim=0, keepdim=True)
            regional_features.append(pooled_region)

        # Combine: (8, 576, 1024)
        wsi_embedding = torch.cat(regional_features, dim=0).to(
            self.device, dtype=torch.float16
        )

        # TODO: Prompt is overwritten, fix
        # Insert image tokens in prompt
        image_tokens = " ".join(["<image>"] * self.wsi_llava_pool_regions)
        prompt = (
            f"WSI Regions: {image_tokens}\n "
            + "Analyze these representative regions and generate a single report. In that report include the diagnosis, tumor grade, TNM staging, and recommended next steps. "
        )

        # Tokenize
        inputs = self.wsi_llava_tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate report
        with torch.no_grad():
            outputs = self.wsi_llava.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                image_features=wsi_embedding,
                max_new_tokens=self.wsi_llava_max_new_tokens,
                do_sample=True,
                temperature=self.wsi_llava_temperature,
            )

        # Decode and return report
        report = self.wsi_llava_tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )[0]
        return report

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

        # Combine: (8, 576, 1024) -> Still small enough for VRAM!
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

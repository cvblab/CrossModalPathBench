import numpy as np
from typing import Tuple, Iterator, Any, Optional
from PIL.Image import Image
import logging
from pathlib import PosixPath
import openslide

from CLAM.WholeSlideImage import WholeSlideImage
from config.config import MaybeToTensor

from torch import cat as torch_cat
from torchvision import transforms


class PatchExtractor:
    def __init__(
        self,
        wsi_path: str | PosixPath,
        patch_size: int,
        img_transforms: transforms = MaybeToTensor(),
        force_patching_at_20x: Optional[bool] = False,
        force_downsample: Optional[int] = -1,
    ):
        """
        Constructor method for PatchExtractor

        :param wsi: WSI OpenSlide instance
        :param patch_size: Patch size
        :param img_transforms: Torchvision transforms to apply to an image (defaults to MaybeToTensor())
        :param force_patching_at_20x: If the image's lowest magnification is 40x, downsample to 20x (True)

        :type wsi: OpenSlide
        :type patch_size: int
        :type: img_transforms: torchvision.transforms
        :param force_patching_at_20x: bool
        """

        # Check args
        if not isinstance(wsi_path, str) and not isinstance(wsi_path, PosixPath):
            raise TypeError(
                f"'wsi' must be of type str or PosixPath, found {type(wsi_path)}"
            )
        if not isinstance(patch_size, int):
            raise TypeError(
                f"'patch_size' must be of type int, found {type(patch_size)}"
            )

        self.wsi = WholeSlideImage(wsi_path)
        self.patch_size = patch_size
        self.img_transforms = img_transforms

        # Default params of CLAM
        self.seg_params = {
            "seg_level": -1,
            "sthresh": 8,
            "mthresh": 7,
            "close": 12,
            "use_otsu": True,
            "keep_ids": [],
            "exclude_ids": [],
        }
        self.filter_params = {"a_t": 10, "a_h": 16, "max_n_holes": 8}
        self.patch_params = {
            "white_thresh": 15,
            "black_thresh": 50,
            "use_padding": True,
            "contour_fn": "four_pt",
            "patch_level": 0,
            "custom_downsample": 1,
            "patch_size": self.patch_size,
            "step_size": self.patch_size,
        }

        # Get seg level
        wsi = self.wsi.getOpenSlide()
        self.seg_params["seg_level"] = wsi.get_best_level_for_downsample(64)

        # If we are not sure the magnification is 40x keep downsample to 1
        try:
            if (
                force_patching_at_20x
                and int(wsi.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, -1))
                == 40
            ):
                logging.info(f"Slide {wsi_path} is at 40x, setting downsample to 2.")
                self.patch_params["custom_downsample"] = 2
        except Exception as e:
            logging.error(f"Error at PatchExtractor - {e}")
            return

        if force_downsample != -1:
            self.patch_params["custom_downsample"] = force_downsample

        return

    def _patch_generator(self) -> Iterator[Tuple[np.ndarray, Any]]:
        """
        Generates the patches from the WSI

        :returns coords: Coordinates of the top-left pixel of the patch
        :rtype coords: np.ndarray
        :return patch: The patch with img_transforms applied
        :rtype patch: Any, depends on the transform
        """
        # Segment
        self.wsi.segmentTissue(**self.seg_params, filter_params=self.filter_params)

        for idx, cont in enumerate(self.wsi.contours_tissue):
            patch_generator = self.wsi._getPatchGenerator(
                cont=cont, cont_idx=idx, save_path="", **self.patch_params
            )

            for patch_dict in patch_generator:
                x, y, _, _, _, _, _, patch, _, _ = tuple(patch_dict.values())

                # Coords
                coords = np.array([x, y])

                # Apply transforms
                patch = self.img_transforms(patch).unsqueeze(0)

                yield coords, patch

    def batch_generate_patches(
        self, batch_size: int = 32
    ) -> Iterator[Tuple[np.ndarray, Tuple[np.ndarray | Image]]]:
        """
        Generator that yields a batches of patches from a WSI

        :param batch_size: Batch size (default = 32)
        :type batch_size: int
        :returns coords, patch: Coordinates and patch (shape B x C x H x W)
        :rtype:
        """

        # Check args
        if not isinstance(batch_size, int):
            raise TypeError(
                f"'batch_size' must be of type int, found {type(batch_size)}"
            )

        # Get generator
        patch_generator = self._patch_generator()

        # Generate batch of patches
        while True:
            coords_list, patch_list = [], []
            try:
                for _ in range(0, batch_size):
                    # Get one patch and stack it
                    # Shape 1 x C x H x W
                    coords, patch = next(patch_generator)
                    patch_list.append(patch)
                    coords_list.append(coords)

                if patch_list:
                    # Patches are already transformed
                    yield np.array(coords_list), torch_cat(patch_list)

            # Generator is empty, we return whatever is left
            except StopIteration:
                # Yield the final partial batch if it exists
                if patch_list:
                    # Patches are already transformed
                    yield np.array(coords_list), torch_cat(patch_list)

                break

from openslide import OpenSlide
import numpy as np
from typing import Tuple, List, Iterator, Iterable
from PIL.Image import Image
import cv2
import sys
from pathlib import Path
import os

sys.path.append(str(Path(os.getcwd()).parent.parent))
from src.utils.utils import check_contour, check_in_holes, isBlackPatch, isWhitePatch
from config.config import PATCH_TRANSFORMS

from torch import cat as torch_cat
from torchvision import transforms


# TODO: Dynamically patch according to magnification level
class PatchExtractor:
    def __init__(
        self,
        wsi: OpenSlide,
        patch_size: int,
        img_transforms: transforms = None,
        area_threshold: int = 10,
        hole_area_threshold: int = 16,
        max_holes: int = 8,
        white_threshold: int = 5,
        black_threshold: int = 40,
    ):
        """
        Constructor method for PatchExtractor

        :param wsi: WSI OpenSlide instance
        :type wsi: OpenSlide
        :param patch_size: Patch size
        :type patch_size: int
        :param img_transforms: Torchvision transforms to apply to an image (defaults to transforms.ToTensor())
        :type: img_transforms: torchvision.transforms
        :param area_threshold: Area threshold to filter contours
        :type area_threshold: int
        :param hole_area_threshold: Hole area threshold to filter
        :type hole_area_threshold: int
        :param max_holes: Maximum holes to take when filtering
        :type max_holes: int
        :param white_threshold: Saturation threshold from which to consider that is a white patch (default 15)
        :type white_threshold: int
        :param black_threshold: Mean RGB Color threshold from which if the mean color is less, we consider it is a black patch (default 50)
        :type black_threshold: int
        """

        # Check args
        if not isinstance(wsi, OpenSlide):
            raise TypeError(f"'wsi' must be of type OpenSlide, found {type(wsi)}")
        if not isinstance(patch_size, int):
            raise TypeError(
                f"'patch_size' must be of type int, found {type(patch_size)}"
            )

        if not isinstance(area_threshold, int):
            raise TypeError(
                f"'area_threshold' must be of type int, found {type(area_threshold)}"
            )
        if not isinstance(hole_area_threshold, int):
            raise TypeError(
                f"'hole_area_threshold' must be of type int, found {type(hole_area_threshold)}"
            )
        if not isinstance(max_holes, int):
            raise TypeError(f"'max_holes' must be of type int, found {type(max_holes)}")
        if not isinstance(white_threshold, int):
            raise TypeError(
                f"'white_threshold' must be of type int, found {type(white_threshold)}"
            )
        if not isinstance(black_threshold, int):
            raise TypeError(
                f"'black_threshold' must be of type int, found {type(black_threshold)}"
            )

        # Attributes
        self.wsi = wsi
        self.patch_size = patch_size
        self.img_transforms = (
            PATCH_TRANSFORMS if img_transforms is None else img_transforms
        )
        self.area_threshold = area_threshold
        self.hole_area_threshold = hole_area_threshold
        self.max_holes = max_holes
        self.white_threshold = white_threshold
        self.black_threshold = black_threshold

        return

    # Taken from CLAM and optimized
    def _assertLevelDownsamples(self):
        level_downsamples = []
        dim_0 = self.wsi.level_dimensions[0]

        for downsample, dim in zip(
            self.wsi.level_downsamples, self.wsi.level_dimensions
        ):
            estimated = (dim_0[0] / dim[0], dim_0[1] / dim[1])

            level_downsamples.append(
                (downsample, downsample)
                if estimated == (downsample, downsample)
                else estimated
            )

        return level_downsamples

    # Taken from CLAM and optimized
    def filter_contours(
        self, contours: Tuple[np.ndarray], hierarchy: Tuple[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Filter contours by area to find holes in the WSI

        :param contours: All the contours
        :type: Tuple[np.ndarray]
        :param hierarchy: Hierarchy of the contours
        :type: Tuple[np.ndarray]
        :param area_threshold: Threshold from which, if lower, we discard the contour (default = 100)
        :type: area_threshold: int
        """
        foreground_contours = []

        # Find indices of foreground contours (parent == -1)
        hierarchy_1 = np.flatnonzero(hierarchy[:, 1] == -1)
        all_holes = []

        # Loop through foreground contour indices
        for cont_idx in hierarchy_1:
            # Get contour
            cont = contours[cont_idx]

            # Indices of holes contained in this contour (children of parent contour)
            holes = np.flatnonzero(hierarchy[:, 1] == cont_idx)

            # Compute contour area (includes holes)
            contour_area = cv2.contourArea(cont)

            # Compute the contour area of each hole
            hole_areas = sum(
                [cv2.contourArea(contours[hole_idx]) for hole_idx in holes]
            )

            # To get actual area of foreground contour region, we subtract the area of the holes
            # Add only if above area threshold
            if contour_area - hole_areas >= self.area_threshold:
                foreground_contours.append(contours[cont_idx])
                all_holes.append(holes)

        hole_contours = []
        for hole_ids in all_holes:
            # Take max_holes largest holes by area
            unfilered_holes = sorted(
                [contours[idx] for idx in hole_ids], key=cv2.contourArea, reverse=True
            )[: self.max_holes]

            filtered_holes = []
            # Filter these holes
            for hole in unfilered_holes:
                if cv2.contourArea(hole) > self.hole_area_threshold:
                    filtered_holes.append(hole)

            hole_contours.append(filtered_holes)

        return foreground_contours, hole_contours

    @staticmethod
    def scaleContourDim(contours, scale):
        return [np.array(cont * scale, dtype="int32") for cont in contours]

    @staticmethod
    def scaleHolesDim(contours, scale):
        return [
            [np.array(hole * scale, dtype="int32") for hole in holes]
            for holes in contours
        ]

    # ref_patch_size is fixed?
    def segmentTissue(self, ref_patch_size=512) -> None:
        """
        Segment the tissue via HSV -> Median thresholding -> Binary threshold
        """
        # Read
        img = np.array(
            self.wsi.read_region(
                (0, 0),
                self.segmentation_level,
                self.wsi.level_dimensions[self.segmentation_level],
            )
        )

        # Convert to HSV space
        img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Apply median blurring
        img = cv2.medianBlur(img[:, :, 1], 7)

        # Thresholding, default parameters taken from CLAM
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)

        # Apply morphologyEx, default parameters taken from CLAM
        kernel = np.ones((12, 12), np.uint8)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

        # Get smallest level downsample
        scale = self.level_downsamples[self.segmentation_level]
        scaled_ref_patch_area = ref_patch_size**2 // (scale[0] * scale[1])

        # Update thresholds
        self.area_threshold = self.area_threshold * scaled_ref_patch_area
        self.hole_area_threshold = self.hole_area_threshold * scaled_ref_patch_area

        # Find and filter contours
        contours, hierarchy = cv2.findContours(
            img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        hierarchy = np.squeeze(hierarchy, axis=(0,))[:, 2:]

        # Filter
        foreground_contours, hole_contours = self.filter_contours(contours, hierarchy)

        # Scale
        self.contours_tissue = self.scaleContourDim(foreground_contours, scale)
        self.holes_tissue = self.scaleHolesDim(hole_contours, scale)

        contour_ids = np.arange(len(self.contours_tissue))

        self.contours_tissue = [self.contours_tissue[i] for i in contour_ids]
        self.holes_tissue = [self.holes_tissue[i] for i in contour_ids]

        return

    def check_patch(
        self,
        contour: Iterable[np.ndarray],
        patch_location: Tuple[int, int],
        holes: Iterable[np.ndarray],
    ) -> bool:
        """
        Checks if a patch that would be extracted at patch_location, contains meaningful information, and is usable.
        That is, we check if it is inside a segmented contour and not inside a hole.

        :param contour: Contour
        :type contour: Iterable[np.ndarray]
        :param patch_location: The top-left coordinates of the patch
        :type point: Tuple[int, int]
        :param holes: Holes obtained via cv2
        :type holes: Iterable[np.ndarray]
        :return: True if the patch is usable, False otherwise.
        :rtype: bool
        """

        # Check if patch is inside a segmented contour
        if check_contour(
            contour=contour, point=patch_location, patch_size=self.patch_size
        ):
            # If contour has associated holes, check that the patch is not inside a hole.
            if holes is not None:
                return not check_in_holes(
                    holes=holes, point=patch_location, patch_size=self.patch_size
                )

            # If contour has no associated holes, all good.
            else:
                return True

        # Not inside a segmented contour, therefore not usable.
        return False

    def _patch_generator(self):
        """
        Private method that makes a patch generator
        """

        self.segmentation_level = len(self.wsi.level_dimensions) - 1
        self.level_downsamples = self._assertLevelDownsamples()

        # Segment WSI (creates self.contours_tissue, self.holes_tissue)
        self.segmentTissue(ref_patch_size=512)

        # Ready to generate
        for cont_idx, contour in enumerate(self.contours_tissue):
            start_x, start_y, w, h = (
                cv2.boundingRect(contour)
                if contour is not None
                else (
                    0,
                    0,
                    self.wsi.level_dimensions[0][0],
                    self.wsi.level_dimensions[0][1],
                )
            )

            # WSI limits
            stop_y = start_y + h
            stop_x = start_x + w

            # Main loop
            for y in range(start_y, stop_y, self.patch_size):
                for x in range(start_x, stop_x, self.patch_size):
                    # Check if patch is usable
                    if not self.check_patch(
                        contour,
                        patch_location=(x, y),
                        holes=self.holes_tissue[cont_idx],
                    ):
                        continue

                    patch = self.wsi.read_region(
                        location=(x, y),
                        level=0,
                        size=(self.patch_size, self.patch_size),
                    ).convert("RGB")

                    if isBlackPatch(
                        np.asarray(patch), black_threshold=self.black_threshold
                    ) or isWhitePatch(
                        np.asarray(patch), white_threshold=self.white_threshold
                    ):
                        continue

                    # Coords and patch
                    # We transform the numpy array into a Tensor. Also, the dimensions of the patch are
                    # H x W x C, but models need the image as C x H x W. And also add the batch dimension, in this case:
                    # 1 x C x H x W
                    yield np.array([x, y]), self.img_transforms(patch).unsqueeze(0)

    def generate_patches(self) -> Iterator[Tuple[np.ndarray, np.ndarray | Image]]:
        """
        Generator that yields a single patch from a WSI
        """
        return self._patch_generator()

    def batch_generate_patches(
        self, batch_size: int = 32
    ) -> Iterator[Tuple[np.ndarray, Tuple[np.ndarray | Image]]]:
        """
        Generator that yields a batches of patches from a WSI

        :param wsi: The WSI to extract patches from
        :type wsi: openslide.Openslide
        :param patch_size: Patch size
        :type patch_size: int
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
                    yield np.array(coords_list), torch_cat(patch_list)

                break

import openslide
import numpy as np
from typing import Tuple, List, Iterator, Iterable
from PIL.Image import Image
import cv2
import sys
from pathlib import Path
import os

sys.path.append(str(Path(os.getcwd()).parent.parent))
from src.utils.utils import check_contour, check_in_holes, isBlackPatch, isWhitePatch

from torch import from_numpy as torch_from_numpy


class PatchExtractor:
    def __init__(
        self,
        area_threshold: int = 10,
        hole_area_threshold: int = 16,
        max_holes: int = 8,
        white_threshold: int = 5,
        black_threshold: int = 40,
        return_tensor=True,
    ):
        """
        Constructor method for PatchExtractor

        :param segmentation_level: At which level to perform segmentation (default = -1, the smallest one)
        :type segmentation_level: int
        :param area_threshold: Area threshold to filter contours
        :type area_threshold: int
        :param hole_area_threshold: Hole area threshold to filter
        :type hole_area_threshold: int
        :param max_holes: Maximum holes to take when filtering
        :type max_holes: int
        :param white_threshold: Saturation threshold from which to consider that is a white patch (default 15)
        :type white_threshold: int
        :param black_threshold: Mean RGB Color threshold from which if the mean color is less, we consider it is a black patch(default 50)
        :type black_threshold: int
        :param return_numpy: Whether to return a numpy array or a PIL.Image (default True)
        """
        # Check args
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
        if not isinstance(return_tensor, bool):
            raise TypeError(
                f"'return_tensor' must be of type bool, found {type(return_tensor)}"
            )

        # Attributes
        self.area_threshold = area_threshold
        self.hole_area_threshold = hole_area_threshold
        self.max_holes = max_holes
        self.white_threshold = white_threshold
        self.black_threshold = black_threshold
        self.return_tensor = return_tensor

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

            # To get actual area of foreground contour region, we substract the area of the holes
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

            if self.return_tensor:
                for y in range(start_y, stop_y, self.patch_size):
                    for x in range(start_x, stop_x, self.patch_size):
                        # Check if patch is usable
                        if not self.check_patch(
                            contour,
                            patch_location=(x, y),
                            holes=self.holes_tissue[cont_idx],
                        ):
                            continue

                        patch = np.array(
                            self.wsi.read_region(
                                location=(x, y),
                                level=0,
                                size=(self.patch_size, self.patch_size),
                            ).convert("RGB")
                        )

                        if isBlackPatch(
                            patch, black_threshold=self.black_threshold
                        ) or isWhitePatch(patch, white_threshold=self.white_threshold):
                            continue

                        # Coords and patch
                        # We transform the numpy array into a Tensor. Also, the dimensions of the patch are
                        # W x H x C, but models need the image as C x W x H
                        yield (x, y), torch_from_numpy(patch).permute((2, 0, 1))

            # Return Patch as PIL.Image
            else:
                for y in range(start_y, stop_y, self.patch_size):
                    for x in range(start_x, stop_x, self.patch_size):
                        # Check if patch is usable
                        if not self.check_patch(
                            contour,
                            patch_location=(x, y),
                            holes=self.holes_tissue[cont_idx],
                        ):
                            continue

                        patch_PIL = self.wsi.read_region(
                            location=(x, y),
                            level=0,
                            size=(self.patch_size, self.patch_size),
                        ).convert("RGB")

                        if isBlackPatch(
                            np.array(patch_PIL), black_threshold=self.black_threshold
                        ) or isWhitePatch(
                            np.array(patch_PIL), white_threshold=self.white_threshold
                        ):
                            continue

                        yield (x, y), patch_PIL

    def generate_patches(
        self, wsi: openslide.OpenSlide, patch_size: int
    ) -> Iterator[Tuple[np.ndarray, np.ndarray | Image]]:
        """
        Generator that yields a patch from a WSI

        :param wsi: The WSI to extract patches from
        :type wsi: openslide.Openslide
        :param patch_size: Patch size
        :type patch_size: int
        :returns coords, patch: Coordenates and patch
        :rtype:
        """

        if not isinstance(wsi, openslide.OpenSlide):
            raise TypeError(
                f"'wsi' must be of type openslide.Openslide, found {type(wsi)}"
            )
        if not isinstance(patch_size, int):
            raise TypeError(
                f"'patch_size' must be of type int, found {type(patch_size)}"
            )

        self.wsi = wsi
        self.patch_size = patch_size
        return self._patch_generator()

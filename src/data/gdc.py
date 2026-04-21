import requests
from requests.exceptions import HTTPError, ConnectionError, ConnectTimeout
from tqdm_loggable.auto import tqdm
import os
import sys
import json
import logging
from typing import Iterable
from pathlib import PosixPath
import subprocess  # nosec B404
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from config.config import (
    GDC_FILES_ENDPOINT,
    GDC_DATA_ENDPOINT,
    GDC_DOWNLOAD_HEADERS,
    GDC_TIMEOUT,
)
from src.utils.utils import check_md5
from src.utils.exceptions import EmptyHitList

from numpy import nan
import pandas as pd
from pydantic import BaseModel, field_validator


# Pydantic validator of GDC API responses
class GDCResponse(BaseModel):
    response: dict

    @field_validator("response", check_fields=False)
    def check_type(cls, response):
        if not isinstance(response, dict):
            raise ValueError('Response returned is not of type "dict"')
        return response

    # If there are no hits, the file is unavailable for download
    @field_validator("response", check_fields=False)
    def check_non_empty(cls, response):
        if len(response["data"]["hits"]) == 0:
            raise EmptyHitList("Found empty hit list, file not available in GDC API")
        return response


class GDCWrapper:
    def __init__(self, slide_ids: Iterable[str] = None):
        """
        Constructor of GDCWrapper

        :param slide_ids: Iterable of strings containing the slide ids
        :type slide_ids: Iterable
        """

        # Instance checks
        if slide_ids is not None:
            if not isinstance(slide_ids, list):
                raise TypeError(f"'slide_ids' must be a list, found {type(slide_ids)}")
            if len(slide_ids) == 0:
                raise ValueError("'slide_ids' cannot be empty")
            if not all([isinstance(elem, str) for elem in slide_ids]):
                raise ValueError("slide_ids must be a list of strings")

            self.slide_ids = slide_ids

        return

    @staticmethod
    def get_slide_data(slide_id: str) -> GDCResponse:
        """
        Calls GDC endpoint to get all data from the given slide_id

        :param slide_id: ID of the WSI slide
        :type slide_id: str

        :return: A Pydantic validated response from the GDC API
        :rtype: GDCResponse
        """

        # Check args
        if not isinstance(slide_id, str):
            raise TypeError(
                f"argument 'slide_id' must be of type 'str', found {type(slide_id)}"
            )

        # Add .svs at the end if it's not in the slide_id
        if not slide_id.endswith(".svs"):
            slide_id += ".svs"

        filters = {
            "op": "=",
            "content": {"field": "file_name", "value": slide_id},
        }

        # What the server must look for
        fields = [
            "md5sum",
            "file_size",
            "cases.project.project_id",
            "cases.disease_type",
            "cases.samples.sample_type",
            "cases.diagnoses.site_of_resection_or_biopsy",
        ]

        # Filters, and how the response must be returned
        params = {
            "filters": json.dumps(filters),
            "fields": ",".join(fields),
        }

        # Attempt to get slide UUID
        # Example slide_id = TCGA-05-4244-01Z-00-DX1.d4ff32cd-38cf-40ea-8213-45c2b100ac01.svs
        try:
            response = requests.get(
                GDC_FILES_ENDPOINT, params=params, timeout=GDC_TIMEOUT
            )
            response.raise_for_status()  # Raises HTTPError

            # Response is a code 200 at this point
            response = GDCResponse(response=response.json())  # Raises ValueError
            return response

        # API HTTPError, we raise it so that the caller function knows what failed
        except HTTPError as he:
            raise HTTPError(
                f"Tried GET request with {slide_id} and got {response.status_code} - Details: {he}"
            )

        # Pydantic Value Error, we raise it so that the caller function knows what failed
        except ValueError as ve:
            raise ValueError(f"PyDantic check failure: {ve}")

        except Exception as e:  # Unexpected exception
            raise e

    # TODO check is self.slide_ids exists and check if use argument or not
    def build_wsi_info_csv(
        self,
        slide_ids: Iterable[str],
        dir_path: str | PosixPath = None,
        csv_name: str = "wsi_info.csv",
        checkpoint: str = None,
        create_if_not_exists: bool = False,
        write_every_n: int = None,
    ) -> None:
        """
        Creates a .csv file will all relevant data of the slide_ids and stores it inside the class object.

        :param dir_path: Path where the .csv file will be created (recommended absolute path).
        If None is passed the csv will only be stored in self.
        :param csv_name: Name of the.csv file (default = wsi_info.csv)
        :param checkpoint: Path to a .csv file with the format described above to resume building (can be the same path as csv_path)
        :param create_if_not_exists: Whether to create the dir_path if it doesn't exist (default = False)
        :param write_every_n: Every n slide_ids processed, write to csv (default None).
        :type dir_path: str | pathlib.PosixPath
        :type csv_path: str
        :type checkpoint: str
        :type create_if_not_exists: bool
        :type write_every_n: int
        """

        # Check args
        if not isinstance(create_if_not_exists, bool):
            raise TypeError(
                f"param 'create_if_not_exists' must be of type bool, found {type(create_if_not_exists)}"
            )

        if dir_path is not None:
            if not isinstance(dir_path, str) and not isinstance(dir_path, PosixPath):
                raise TypeError(
                    f"param 'dir_path' must be of type str or pathlib.PosixPath, found {type(dir_path)}"
                )

            if not os.path.isdir(dir_path) and not create_if_not_exists:
                raise FileNotFoundError(
                    f"{dir_path} does not exist or is not a directory."
                )

            # Create dir
            os.makedirs(name=dir_path, exist_ok=True)

        if not isinstance(csv_name, str):
            raise TypeError(
                f"param 'csv_name' must be of type str, found {type(csv_name)}"
            )

        if checkpoint is None:
            wsi_dict = {
                "slide_id": [],
                "slide_uuid": [],
                "md5_checksum": [],
                "file_size_mb": [],
                "disease_type": [],
                "project_id": [],
                "site_of_resection_or_biopsy": [],
                "sample_type": [],
            }
            slide_ids = self.slide_ids

        elif not isinstance(checkpoint, str):
            raise TypeError(
                f"param 'checkpoint' must be of type str, found {type(checkpoint)}"
            )
        elif not os.path.exists(path=checkpoint):
            raise FileNotFoundError(f"{checkpoint} does not exist")
        else:
            # Get checkpoint
            wsi_dict = (
                pd.read_csv(checkpoint)
                .drop(columns="Unnamed: 0")
                .to_dict(orient="list")
            )

            # Remove already downloaded slides
            slide_ids = set(self.slide_ids)
            downloaded_ids = set(wsi_dict["slide_id"])
            slide_ids.difference_update(downloaded_ids)

        if write_every_n is not None and not isinstance(write_every_n, int):
            raise TypeError(
                f"param 'write_every_n' must be of type int, found {type(write_every_n)}"
            )

        for idx, slide_id in enumerate(
            tqdm(slide_ids, desc="Building csv...", total=len(slide_ids))
        ):
            # Get slide data
            response = self.get_slide_data(
                slide_id=slide_id, return_none_on_failure=True
            )

            if response is None:
                wsi_dict["slide_id"].append(slide_id)
                wsi_dict["slide_uuid"].append("Unavailable")
                wsi_dict["md5_checksum"].append("Unavailable")
                wsi_dict["file_size_mb"].append(nan)
                wsi_dict["disease_type"].append("Unavailable")
                wsi_dict["project_id"].append("Unavailable")
                wsi_dict["site_of_resection_or_biopsy"].append("Unavailable")
                wsi_dict["sample_type"].append("Unavailable")
            else:
                # After validation, dump
                response = response.model_dump()["response"]["data"]["hits"][0]

                # Everything is correct, collect the data
                wsi_dict["slide_id"].append(slide_id)
                wsi_dict["slide_uuid"].append(response["id"])
                wsi_dict["md5_checksum"].append(response["md5sum"])
                wsi_dict["file_size_mb"].append(round(response["file_size"] / 2**20))
                wsi_dict["disease_type"].append(response["cases"][0]["disease_type"])
                wsi_dict["project_id"].append(
                    response["cases"][0]["project"]["project_id"]
                )
                wsi_dict["site_of_resection_or_biopsy"].append(
                    response["cases"][0]["diagnoses"][0]["site_of_resection_or_biopsy"]
                )
                wsi_dict["sample_type"].append(
                    response["cases"][0]["samples"][0]["sample_type"]
                )

            if (idx + 1) % write_every_n == 0:
                self.wsi_info = pd.DataFrame(data=wsi_dict)

                if dir_path is not None:
                    print(
                        f"Writing partial csv... Progress: {len(wsi_dict['slide_id'])} / {len(slide_ids)}"
                    )
                    self.wsi_info.to_csv(
                        path_or_buf=os.path.join(dir_path, csv_name), index=False
                    )

        self.wsi_info = pd.DataFrame(data=wsi_dict)

        # Write dataframe
        if dir_path is not None:
            self.wsi_info.to_csv(
                path_or_buf=os.path.join(dir_path, csv_name), index=False
            )

        print("Done.")

        return

    @staticmethod
    def download_wsi(
        slide_id: str,
        dir_path: str,
        filename: str,
        check_md5_at_end: bool = True,
    ) -> None | bool:
        """
        *OUTDATED:*
        Downloads the WSI in .svs format given the slide_id, and a directory path and filename to store it.
        an API call will be done.

        :param slide_id: ID of the WSI slide.
        :param dir_path: Path to the directory to store the WSI (recommended absolute path). Will create a one if it doesn't exist
        :param filename: Name of the WSI file.
        :param check_md5_at_end: Whether to compute the md5 checksum at the end of downloading for corruption checking (default True).
        :type slide_id: str
        :type dir_path: str
        :type filename: str
        :type check_md5_at_end: bool
        :return: None if check_md5_at_end = False
        :return True if file not corrupted, false otherwise (only when check_md5_at_end = True)
        :rtype: None | bool
        """

        # Check args
        if not isinstance(slide_id, str):
            raise TypeError(
                f"argument 'slide_id' must be of type 'str', found {type(slide_id)}"
            )
        if not isinstance(dir_path, str):
            raise TypeError(
                f"argument 'dir_path' must be of type 'str', found {type(dir_path)}"
            )
        if not os.path.isdir(dir_path):
            # Create dir
            os.makedirs(dir_path, exist_ok=True)

        if not isinstance(filename, str):
            raise TypeError(
                f"argument 'filename' must be of type 'str', found {type(filename)}"
            )

        if not isinstance(check_md5_at_end, bool):
            raise TypeError(
                f"argument 'check_md5_at_end' must be of type 'bool', found {type(check_md5_at_end)}"
            )

        # In case we forgot to put '.svs' at end
        if not filename.endswith(".svs"):
            filename += ".svs"

        # Get slide data, raises HTTPError or PyDantic ValueError
        try:
            wsi_data = GDCWrapper.get_slide_data(slide_id).model_dump()["response"][
                "data"
            ]["hits"][0]
        except HTTPError as he:
            raise he
        except ValueError as ve:
            raise ve
        except Exception as e:  # Unexpected exception
            raise e

        slide_uuid = wsi_data["id"]
        target_md5 = wsi_data["md5sum"]

        # Make request
        response = requests.get(
            GDC_DATA_ENDPOINT + slide_uuid,
            headers=GDC_DOWNLOAD_HEADERS,
            stream=True,
            timeout=GDC_TIMEOUT,
        )

        # In case we want to handle specific exceptions in the future
        try:
            response.raise_for_status()
        except (HTTPError, ConnectionError, ConnectTimeout) as error:
            raise error
        except Exception as e:  # Unexpected exception
            raise e

        # Save the file
        total_size = int(response.headers.get("content-length", 0))
        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading WSI {slide_id}",
            file=sys.stdout,
        ) as progress_bar:
            with open(os.path.join(dir_path, filename), "wb") as f:
                for data in response.iter_content(chunk_size=1048576):  # 1MB
                    f.write(data)
                    progress_bar.update(len(data))

        if check_md5_at_end:
            is_correct = check_md5(
                path=os.path.join(dir_path, filename), target_md5=target_md5
            )

            return is_correct

        return

    @staticmethod
    def _download_batch(
        slide_uuids: Iterable[str], dir_path: str | PosixPath, retries: int = 10
    ):
        """
        Function for ThreadPool that download a WSI using gdc-client
        :param slide_uuids: List of slide uuid of the WSIs
        :param dir_path: Path where the WSI is stored
        :param retries: Number of retries

        :type slide_uuids: Iterable[str]
        :type dir_path: str | PosixPath
        :type retries: int
        """

        # Command for gdc-client
        cmd = ["gdc-client", "download", "-d", dir_path, *slide_uuids, "--latest"]
        error_count = 0

        for attempt in range(1, retries + 1):
            try:
                # Keep in mind of CWE-78 if you run this code by yourself!
                subprocess.run(cmd, check=True, shell=False)  # nosec B603

                # Return success status and the number of errors encountered
                return True, error_count, len(slide_uuids)
            except subprocess.CalledProcessError as ce:
                error_count += 1
                if attempt < retries:
                    time.sleep(30 * attempt)
                    logging.error(
                        f"Download attempt {attempt} failed.  Waiting {30 * attempt} seconds and retrying... Error: {ce}"
                    )
                else:
                    logging.error(
                        f"Max retries reached ({attempt} / {retries + 1}) reached. Skipping"
                    )
                    return False, error_count, len(slide_uuids)

    @staticmethod
    def parallel_download(
        slide_ids: Iterable[str],
        dir_path: str | PosixPath,
        batch_size: int = 5,
        max_workers: int = 2,
        **kwargs,
    ):
        """
        Downloads a batch of slides in parallel using gdc-client for better performance

        :param slide_ids: List of the slide ids to download
        :param dir_path: Path to store the WSIs
        :param batch_size: The amount of batch downloads of slide_ids (len(slide_ids) / batch_size)
        :param max_workers: How many parallel workers independently download batches

        :type slide_ids: Iterable[str]
        :type dir_path: str | PosixPath
        :type batch_size: int
        :type max_workers: int
        """

        def batch_list(lst, size):
            """Helper function that yields batches of the list"""
            for i in range(0, len(lst), size):
                yield lst[i : i + size]

        # For each slide, get slide data, raises PyDantic ValueError
        slide_uuids = []
        total_slides, total_errors = 0, 0
        for slide_id in slide_ids:
            try:
                wsi_data = GDCWrapper.get_slide_data(slide_id).model_dump()["response"][
                    "data"
                ]["hits"][0]
                slide_uuids.append(wsi_data["id"])
            # EmptyHitList
            except ValueError as ve:
                logging.error(
                    f"Empty hit list when downloading WSI {slide_id}, skipping - Details: {ve}"
                )
                slide_uuids.append(None)
                total_errors += 1
            except Exception as e:  # Unexpected exception
                logging.exception(
                    f"Unexpected Exception when getting WSI data {slide_id} - Details: {e}"
                )
                slide_uuids.append(None)
                total_errors += 1

        # Filter UUIDs that do not exist or raised an error
        filtered_slide_uuids = [elem for elem in slide_uuids if elem is not None]

        # Log how many slides are being downloaded
        logging.info(
            f"Attempting to download {len(filtered_slide_uuids)}/{len(slide_uuids)} slides"
        )

        # Make store directory
        os.makedirs(dir_path, exist_ok=True)

        # Divide slide_uuids into batches for parallel downloading
        uuid_batches = list(batch_list(filtered_slide_uuids, batch_size))

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            download_results = [
                executor.submit(GDCWrapper._download_batch, batch, dir_path, **kwargs)
                for batch in uuid_batches
            ]

            for result in as_completed(download_results):
                success, error_count, n_slides = result.result()
                total_slides += n_slides
                total_errors += error_count

        logging.info(
            f"Successfully Downloaded {total_slides}/{len(slide_uuids)} slides"
        )
        return slide_uuids, total_errors

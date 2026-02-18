import requests
from tqdm import tqdm
import traceback
import os
import time
import sys
from pathlib import Path
import json
from typing import Iterable
from urllib.error import HTTPError
from pathlib import PosixPath

# Adjust path to reach data and config
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import GDC_FILES_ENDPOINT, GDC_DATA_ENDPOINT, GDC_DOWNLOAD_HEADERS
from src.utils.utils import check_md5

from numpy import nan
import pandas as pd
from pydantic import BaseModel, field_validator


# Pydantic validator of GDC API responses
class GDCResponse(BaseModel):
    response: dict

    # If there are no hits, the file is unavailable for download
    @field_validator("response", check_fields=False)
    def check_type(cls, response):
        if not isinstance(response, dict):
            raise ValueError('Response returned is not of type "dict"')
        return response

    @field_validator("response", check_fields=False)
    def check_non_empty(cls, response):
        if len(response["data"]["hits"]) == 0:
            raise ValueError("Found empty hit list, file not available")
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
    def get_slide_data(
        slide_id: str, return_none_on_failure: bool = False
    ) -> GDCResponse:
        """
        Calls GDC endpoint to get all data from the given slide_id

        :param slide_id: ID of the WSI slide
        :type slide_id: str
        :param return_none_on_failure: Whether to return None if API call fails (True), or raise a exception (False)
        :type return_none_on_failure: bool
        :return: A Pydantic validated response from the GDC API
        :rtype: GDCResponse
        """

        # Check args
        if not isinstance(slide_id, str):
            raise TypeError(
                f"argument 'slide_id' must be of type 'str', found {type(slide_id)}"
            )

        filters = {
            "op": "=",
            "content": {"field": "file_name", "value": slide_id + ".svs"},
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
            response = requests.get(GDC_FILES_ENDPOINT, params=params)
            response.raise_for_status()  # Raises HTTPError

            # Response is a code 200 at this point
            response = GDCResponse(response=response.json())  # Raises ValueError
            return response

        # API HTTPError
        except HTTPError:
            if return_none_on_failure:
                return None

            traceback.print_exc()
            raise

        # Pydantic Value Error
        except ValueError:
            if return_none_on_failure:
                return None

            traceback.print_exc()
            raise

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
        create_if_not_exists: bool = False,
        max_retries: int = 3,
        check_md5_at_end: bool = True,
    ) -> None | bool:
        """
        Downloads the WSI in .svs format given the slide_id, and a directory path and filename to store it.
        an API call will be done.

        :param slide_id: ID of the WSI slide.
        :param dir_path: Path to the directory to store the WSI (recommended absolute path).
        :param filename: Name of the WSI file.
        :param create_if_not_exists: Whether to create a directory to store the file in case it doesn't exist.
        :param max_retries: Number of retries in case a connection error occurs.
        :param check_md5_at_end: Whether to compute the md5 checksum at the end of downloading for corruption checking (default True).
        :type slide_id: str
        :type dir_path: str
        :type filename: str
        :type create_if_not_exists: bool
        :type max_retries: int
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
        if not isinstance(create_if_not_exists, bool):
            raise TypeError(
                f"argument 'create_if_not_exists' must be of type bool, found {type(create_if_not_exists)}"
            )
        if not isinstance(dir_path, str):
            raise TypeError(
                f"argument 'dir_path' must be of type 'str', found {type(dir_path)}"
            )
        if not os.path.isdir(dir_path):
            if not create_if_not_exists:
                raise FileNotFoundError(
                    f"{dir_path} does not exist or is not a directory."
                )

            # Create dir
            os.makedirs(dir_path, exist_ok=True)

        if not isinstance(filename, str):
            raise TypeError(
                f"argument 'filename' must be of type 'str', found {type(filename)}"
            )
        if max_retries is not None and not isinstance(max_retries, int):
            raise TypeError(
                f"argument 'max_retries' must be of type 'int', found {type(max_retries)}"
            )
        if not isinstance(check_md5_at_end, bool):
            raise TypeError(
                f"argument 'check_md5_at_end' must be of type 'bool', found {type(check_md5_at_end)}"
            )

        # In case we forgot to put '.svs' at end
        if not filename.endswith(".svs"):
            filename += ".svs"

        # Get slide data
        wsi_data = GDCWrapper.get_slide_data(slide_id=slide_id).model_dump()[
            "response"
        ]["data"]["hits"][0]
        slide_uuid = wsi_data["id"]
        target_md5 = wsi_data["md5sum"]

        for _ in range(max_retries):
            try:
                response = requests.get(
                    GDC_DATA_ENDPOINT + slide_uuid,
                    headers=GDC_DOWNLOAD_HEADERS,
                    stream=True,
                )
                response.raise_for_status()

                # Save the file
                total_size = int(response.headers.get("content-length", 0))
                with tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    desc=f"Downloading WSI {slide_id}",
                ) as progress_bar:
                    with open(os.path.join(dir_path, filename), "wb") as f:
                        for data in response.iter_content(chunk_size=1024):
                            progress_bar.update(len(data))
                            f.write(data)
                            f.flush()

                # If we are done, exit loop
                break

            except HTTPError:
                print("HTTP error occurred, waiting 30 seconds before trying again")
                time.sleep(30)
                progress_bar.clear()
            except requests.exceptions.ConnectionError:
                print(
                    "Connection error occurred, waiting 30 seconds before trying again"
                )
                time.sleep(30)
                progress_bar.clear()

        if check_md5_at_end:
            is_correct = check_md5(
                path=os.path.join(dir_path, filename), target_md5=target_md5
            )
            print(f"MD5 Checksum correct?: {is_correct}")
            return is_correct

        return

    # TODO: This method is necessary?
    def download_all_wsi(
        self,
        dir_path: str,
        wsi_info_csv: pd.DataFrame = None,
        create_if_not_exists: bool = False,
        max_retries: int = 3,
        check_md5_at_end: bool = True,
    ) -> None | bool:
        """
        Downloads all WSIs in self.slide_ids
        :param dir_path: Path to the directory to store the WSIs (recommended absolute path).
        :param wsi_info_csv: CSV where 'slide_uuid' and 'md5_checksum' are stored, the csv must have 'slide_id' as the index column.
        If not provided, an API call will be done to get those fields. You can also pass self.wsi_info if you ran build_wsi_info_csv() before
        :param create_if_not_exists: Whether to create a directory to store the file in case it doesn't exist.
        :param max_retries: Number of retries in case a connection error occurs.
        :param check_md5_at_end: Whether to compute the md5 checksum at the end of downloading for corruption checking (default True).
        :type dir_path: str
        :type wsi_info_csv: pd.DataFrame
        :type create_if_not_exists: bool
        :type max_retries: int
        :type check_md5_at_end: bool
        :return: None if check_md5_at_end = False
        :return True if file not corrupted, false otherwise (only when check_md5_at_end = True)
        :rtype: None | bool
        """
        # Check args
        if not isinstance(create_if_not_exists, bool):
            raise TypeError(
                f"argument 'create_if_not_exists' must be of type bool, found {type(create_if_not_exists)}"
            )
        if not isinstance(dir_path, str):
            raise TypeError(
                f"argument 'dir_path' must be of type 'str', found {type(dir_path)}"
            )
        if not os.path.isdir(dir_path):
            if not create_if_not_exists:
                raise FileNotFoundError(
                    f"{dir_path} does not exist or is not a directory."
                )

            # Create dir
            os.makedirs(path=dir_path, exist_ok=True)

        if wsi_info_csv is not None and not isinstance(wsi_info_csv, pd.DataFrame):
            raise TypeError(
                f"argument 'wsi_info_csv' must be of type 'pd.DataFrame', found {type(wsi_info_csv)}"
            )
        if max_retries is not None and not isinstance(max_retries, int):
            raise TypeError(
                f"argument 'max_retries' must be of type 'int', found {type(max_retries)}"
            )
        if not isinstance(check_md5_at_end, bool):
            raise TypeError(
                f"argument 'check_md5_at_end' must be of type 'bool', found {type(check_md5_at_end)}"
            )
        for slide in self.slide_ids:
            GDCWrapper.download_wsi(
                slide_id=slide,
                dir_path=dir_path,
                filename=slide,
                wsi_info_csv=wsi_info_csv,
                create_if_not_exists=create_if_not_exists,
                check_md5_at_end=check_md5_at_end,
            )

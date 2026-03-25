import os
import sys

import logging

from src.data.gdc import GDCWrapper

from requests import HTTPError, ConnectTimeout
from argparse import ArgumentParser
import time
import pandas as pd

parser = ArgumentParser()
parser.add_argument(
    "-s",
    "--store_path",
    required=True,
    type=str,
    dest="store_path",
    help="Path to store images",
)
parser.add_argument(
    "-c",
    "--csv_path",
    required=True,
    type=str,
    dest="csv_path",
    help="Path to csv container TCGA slide ids",
)
parser.add_argument(
    "-n",
    "--n_imgs",
    required=True,
    type=int,
    dest="n_imgs",
    default=100,
    help="Number of images to download (to control disk size). Set to -1 to download all",
)
parser.add_argument(
    "-r",
    "--max_retries",
    required=False,
    type=int,
    dest="max_retries",
    default=10,
    help="Maximum number of retries every download",
)


def attempt_download(slide_id: str, store_path: str, max_retries: int) -> bool:
    """
    Attempts to download a WSI from GDC

    :param slide_id: The slide id
    :type slide_id: str

    :returns: True if the download is correct, False otherwise
    """
    # Attempt to download WSI in a temporary storage. Since there can be errors when downloading
    # we have max_retries parameters
    for retry in range(1, max_retries + 1):
        # Attempt download
        try:
            correct_download = GDCWrapper.download_wsi(
                slide_id=slide_id,
                dir_path=store_path,
                filename=slide_id,
                check_md5_at_end=True,
            )

            # File downloaded, but wrong MD5
            if not correct_download:
                logging.error(
                    f"Incorrect MD5 checksum of {slide_id}, retrying ({retry} / {max_retries + 1})"
                )
                continue

            logging.info(f"Correct MD5 Checksum for {slide_id}")
            return True

        # We catch any error, but don't stop pipeline
        except ValueError as ve:
            logging.error(
                f"Empty hit list when downloading WSI {slide_id}, skipping - Details: {ve}"
            )

            # Stop retrying
            return False

        except (HTTPError, ConnectionError, ConnectTimeout) as error:
            logging.exception(
                f"Network Exception when downloading WSI {slide_id} ({retry} / {max_retries + 1}) - Details: {error}"
            )

            # Before re attempting the download, we wait some time
            time.sleep(30 * retry)

            # TODO: Prometheus Export status = 'retrying'
            continue

        except Exception as e:
            logging.exception(
                f"Unexpected Exception when downloading WSI {slide_id} ({retry} / {max_retries + 1}) - Details: {e}"
            )

            # Before re attempting the download, we wait some time
            time.sleep(30 * retry)

            # TODO: Prometheus Export status = 'sleeping'
            continue

    # Max retries reached and didn't download, skip it
    return False


def main():

    args = parser.parse_args()

    os.makedirs(args.store_path, exist_ok=True)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    file_log_path = os.path.join(args.store_path, "gdc_downloads.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    df = pd.read_csv(args.csv_path, index_col=0)

    n_downloaded = 0
    for idx, row in enumerate(df.iterrows()):
        slide_id, already_downloaded = row[0], row[1].iloc[0]
        if already_downloaded:
            continue

        correct_download = attempt_download(slide_id, args.store_path, args.max_retries)

        if not correct_download:
            logging.error(f"Skipping WSI {slide_id}")
        else:
            df.loc[slide_id, "downloaded"] = True
            df.to_csv(args.csv_path)

            logging.info(f"Progress: {idx + 1} / {df.shape[0]}")
            n_downloaded += 1

        if n_downloaded >= args.n_imgs:
            logging.info(
                f"Number of downloaded images ({n_downloaded}) reached n_imgs (= {args.n_imgs}), stopping."
            )
            break

    return


if __name__ == "__main__":
    main()

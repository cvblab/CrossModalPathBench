import os
import sys
import shutil
import logging

from src.data.gdc import GDCWrapper

from argparse import ArgumentParser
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
    help="Number of images to download as a batch",
)

parser.add_argument(
    "-w",
    "--max_workers",
    required=False,
    type=int,
    dest="max_workers",
    default=4,
    help="Number of slides downloaded in parallel",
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

    df_checkpoint = pd.read_csv(args.csv_path, index_col=0)
    df = pd.read_csv(args.csv_path)

    def batch_tcga_df(tcga_df, batch_size):
        """Helper function that returns batch of the tcga dataframe"""
        for i in range(0, len(tcga_df), batch_size):
            yield [
                (slide_id, already_downloaded)
                for slide_id, already_downloaded in tcga_df.iloc[
                    i : i + batch_size
                ].values
            ]

    n_downloaded, total_errors = 0, 0
    # Get batches of slide ids and reports
    for batch in batch_tcga_df(df, batch_size=args.n_imgs):
        # Get slide ids and reports of the batch
        slide_ids = [elem[0] for elem in batch if not elem[1]]

        # Get another batch
        if len(slide_ids) == 0:
            continue

        # Download batch of slides
        slide_uuids, error = GDCWrapper.parallel_download(
            slide_ids=slide_ids,
            dir_path=os.path.join(args.store_path),
            max_workers=args.max_workers,
            retries=args.max_retries,
        )

        total_errors += error
        n_downloaded += len(slide_uuids)

        for slide_id in slide_ids:
            df_checkpoint.loc[slide_id, "downloaded"] = True

        df_checkpoint.to_csv(args.csv_path)

        for slide_id, slide_uuid in zip(slide_ids, slide_uuids):
            if slide_uuid is None:
                continue

            # Move up one directory
            shutil.move(
                src=os.path.join(args.store_path, slide_uuid, slide_id + ".svs"),
                dst=os.path.join(args.store_path, slide_id + ".svs"),
            )

            # Delete uuid dir
            shutil.rmtree(os.path.join(args.store_path, slide_uuid))

        logging.info(f"Progress: {n_downloaded} / {df.shape[0]}")
        logging.info(f"Number of errors: {total_errors}")

        if n_downloaded >= args.n_imgs:
            logging.info(
                f"Number of downloaded images ({n_downloaded}) reached n_imgs (= {args.n_imgs}), stopping."
            )
            break
        break
    return


if __name__ == "__main__":
    main()

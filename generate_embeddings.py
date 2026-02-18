import os
import sys
import json
from argparse import ArgumentParser

from src.pipeline.pipeline import Pipeline

from dotenv import load_dotenv

arg_parser = ArgumentParser(
    description="Generate and store embeddings of patches of a WSI of different models"
)
embed_options = arg_parser.add_argument_group(
    title="Embedding options", description="Which embeddings to extract."
)
data_source = arg_parser.add_argument_group(
    title="Data sources", description="Where to get the data from."
)

# Where to store pipeline output
arg_parser.add_argument(
    "--store_path",
    type=str,
    required=False,
    dest="store_path",
    help="Path to where to store the pipeline output",
)

# Which embeddings to extract
# embed_options.add_argument('--embed_wsi', type = bool, action = 'store_true', required = False, dest = 'embed_wsi', help = 'Whether to embed WSIs or not')
# embed_options.add_argument('--embed_patches', type = bool, action = 'store_true', required = False, dest = 'embed_patches', help = 'Whether to embed patches of WSIs or not')
# embed_options.add_argument('--embed_text', type = bool, action = 'store_true', required = False, dest = 'embed_text', help = 'Whether to embed text reports or not.')

# Data sources
# Path to WSI pickle list
data_source.add_argument(
    "--wsi_list",
    type=str,
    required=False,
    dest="wsi_list",
    help="Path to a pickle file which contains a list of TCGA WSI IDs to download from GDC-TCGA."
    " If used together with --wsi_path both things will be used and joined",
)

# Path to WSI folder
data_source.add_argument(
    "--wsi_path",
    type=str,
    required=False,
    dest="wsi_path",
    help="Path to a folder containing WSIs in .svs format."
    " If used together with --wsi_list both things will be used and joined",
)

# Path to text report pickle list
data_source.add_argument(
    "--text_list",
    type=str,
    required=False,
    dest="text_list",
    help="Path to a pickle file which contains a list of reports."
    "If used together with --wsi_path both things will be used and joined.",
)

execution_context = arg_parser.add_mutually_exclusive_group(required=False)
# arg_parser.add_argument('-r','--retries', type = int, required = True, dest = 'retries', help = 'Number of retries in case a download fails', default = 1)


def main():

    # Default values
    load_dotenv()

    # Arguments
    # TODO: add args
    # args = arg_parser.parse_args()

    # --------=| Parse env variables |=-------------
    # Models
    try:
        models_to_use = json.loads(os.getenv("MODELS_TO_USE"))
    except Exception as e:
        print("Error when parsing MODELS_TO_USE", file=sys.stderr)
        raise e

    # Path where the pipeline will store the results
    pipeline_store_path = os.getenv("PIPELINE_STORE_PATH")
    if pipeline_store_path is None or not os.path.exists(pipeline_store_path):
        print(
            "Error, PIPELINE_STORE_PATH is not defined or path does not exist",
            file=sys.stderr,
        )
        raise ValueError(
            "Error, PIPELINE_STORE_PATH is not defined or path does not exist"
        )

    # Patch sizes
    try:
        patch_sizes = json.loads(os.getenv("PATCH_SIZES"))
    except Exception as e:
        print("Error when parsing PATCH_SIZES", file=sys.stderr)
        raise e

    # Path to a .csv containing TCGA valid slides and associated reports
    tcga_wsi_report_dataframe = os.getenv("TCGA_DATAFRAME_CONTAINER_PATH")
    if tcga_wsi_report_dataframe is None:
        print("TCGA_DATAFRAME_CONTAINER_PATH not defined, skipping", file=sys.stdout)
    else:
        if not os.path.exists(tcga_wsi_report_dataframe):
            print(
                f"Error, file {tcga_wsi_report_dataframe} does not exist",
                file=sys.stderr,
            )
            raise FileNotFoundError(
                f"Error, file {tcga_wsi_report_dataframe} does not exist"
            )

    # Path to a directory where the are raw WSI files
    wsi_directory = os.getenv("WSI_DIRECTORY_CONTAINER_PATH")
    if wsi_directory is None:
        print(
            "Environment variable WSI_DIRECTORY not defined, skipping", file=sys.stdout
        )
    else:
        if not os.path.exists(wsi_directory):
            print(f"Error, path {wsi_directory} does not exist", file=sys.stderr)
            ValueError(f"Error, path {wsi_directory} does not exist")

    # Path to a directory where the are raw WSI files
    report_dataframe = os.getenv("REPORT_DATAFRAME_CONTAINER_PATH")
    if report_dataframe is None:
        print(
            "Environment variable REPORT_DATAFRAME not defined, skipping",
            file=sys.stdout,
        )
    else:
        if not os.path.exists(report_dataframe):
            print(f"Error, path {report_dataframe} does not exist", file=sys.stderr)
            raise ValueError(f"Error, path {report_dataframe} does not exist")

    # Parse boolean environment variables
    use_cuda = os.getenv("USE_CUDA", False)
    if isinstance(use_cuda, str) and use_cuda.lower() == "true":
        use_cuda = True
    else:
        use_cuda = False

    create_if_not_exists = os.getenv("CREATE_STORE_PATH_IF_NOT_EXISTS", False)
    if isinstance(create_if_not_exists, str) and create_if_not_exists.lower() == "true":
        create_if_not_exists = True
    else:
        create_if_not_exists = False

    enable_observability = os.getenv("ENABLE_OBSERVABILITY", False)
    if isinstance(enable_observability, str) and enable_observability.lower() == "true":
        enable_observability = True
    else:
        enable_observability = False

    # TODO: Get a subset of pipeline_dataframe per workers
    # ENV VARIABLES: LOWER_INDEX, UPPER_INDEX

    # Create pipeline
    pipeline = Pipeline(
        models_to_use=models_to_use,
        store_path=pipeline_store_path,
        patch_sizes=patch_sizes,
        tcga_wsi_report_dataframe=tcga_wsi_report_dataframe,
        wsi_directory=wsi_directory,
        report_dataframe=report_dataframe,
        create_if_not_exists=create_if_not_exists,
        use_cuda=use_cuda,
        enable_observability=enable_observability,
        exporter_port=int(os.getenv("EXPORTER_PORT", 9090)),
        # kwargs for PatchExtractor
        area_threshold=int(os.getenv("AREA_THRESHOLD", 100)),
        hole_area_threshold=int(os.getenv("HOLE_AREA_THRESHOLD", 16)),
        max_holes=int(os.getenv("MAX_HOLES", 8)),
        white_threshold=int(os.getenv("WHITE_THRESHOLD", 15)),
        black_threshold=int(os.getenv("BLACK_THRESHOLD", 50)),
        return_tensor=True,
    )

    # Run it
    pipeline.begin()
    print("All done.")
    return


if __name__ == "__main__":
    main()

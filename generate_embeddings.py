import os
import sys

from config.config import PipelineSettings

import logging

os.environ["PERCEIVER_MEM_EFF_ATTN"] = "false"

from src.pipeline.pipeline import Pipeline

from dotenv import load_dotenv
from torch.cuda import is_available as cuda_is_available


def main():

    # Default values
    load_dotenv()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Parse .env
    try:
        settings = PipelineSettings()
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error {e}")
        return

    file_log_path = os.path.join(settings.pipeline_store_path, "pipeline.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    # Create pipeline
    pipeline = Pipeline(
        # Required
        models_to_use=settings.models_to_use,
        store_path=settings.pipeline_store_path,
        patch_sizes=settings.patch_sizes,
        device=settings.devices[0] if cuda_is_available() else "cpu",
        tcga_wsi_report_dataframe=settings.tcga_wsi_report_dataframe,
        wsi_directory=settings.wsi_directory,
        report_dataframe=settings.report_dataframe,
        batch_size=settings.batch_size,
        # Observability
        enable_observability=settings.enable_observability,
        exporter_port=settings.exporter_port,
        bind_address=settings.bind_address,
        push_gateway_url=settings.push_gateway_url,
        push_gateway_job=settings.push_gateway_job,
        # kwargs for PatchExtractor
        area_threshold=settings.area_threshold,
        hole_area_threshold=settings.area_threshold,
        max_holes=settings.max_holes,
        white_threshold=settings.white_threshold,
        black_threshold=settings.black_threshold,
        # Arguments for GDCWrapper
        max_retries=settings.max_retries,
    )

    # Run it
    pipeline.begin()
    print("All done.")

    return


if __name__ == "__main__":
    main()

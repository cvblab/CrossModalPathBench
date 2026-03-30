import sys

from config.config import MultiProcPipelineSettings
from src.pipeline.mp_pipeline import MultiProcessPipeline
import torch.multiprocessing as torch_mp

import logging

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Parse arguments
    try:
        mp_settings = MultiProcPipelineSettings()
        torch_mp.set_start_method("spawn")
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error {e}")

    mpp = MultiProcessPipeline(
        # Required
        models_to_use=mp_settings.models_to_use,
        store_path=mp_settings.pipeline_store_path,
        patch_sizes=mp_settings.patch_sizes,
        devices=mp_settings.devices,
        tcga_wsi_report_dataframe=mp_settings.tcga_wsi_report_dataframe,
        wsi_directory=mp_settings.wsi_directory,
        report_dataframe=mp_settings.report_dataframe,
        batch_size=mp_settings.batch_size,
        # Observability
        enable_observability=mp_settings.enable_observability,
        exporter_port=mp_settings.exporter_port,
        bind_address=mp_settings.bind_address,
        push_gateway_url=mp_settings.push_gateway_url,
        push_gateway_job=mp_settings.push_gateway_job,
        # kwargs for PatchExtractor
        area_threshold=mp_settings.area_threshold,
        hole_area_threshold=mp_settings.area_threshold,
        max_holes=mp_settings.max_holes,
        white_threshold=mp_settings.white_threshold,
        black_threshold=mp_settings.black_threshold,
        # Arguments for GDCWrapper
        max_retries=mp_settings.max_retries,
    )

    mpp.begin()

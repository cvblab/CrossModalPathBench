import sys
import os

from config.config import MultiProcPipelineSettings
from src.pipeline.mp_pipeline import MultiProcessPipeline
import torch.multiprocessing as torch_mp

import logging
import multiprocessing_logging

if __name__ == "__main__":
    torch_mp.set_start_method("spawn")

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    multiprocessing_logging.install_mp_handler()

    # Parse arguments
    try:
        mp_settings = MultiProcPipelineSettings().model_dump()
        logging.info("Arguments correctly parsed")

    except Exception as e:
        logging.critical(f"Configuration error {e}")

    file_log_path = os.path.join(mp_settings["pipeline_store_path"], "mp_pipeline.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    mpp = MultiProcessPipeline(**mp_settings)
    mpp.begin()
    print("All done.")

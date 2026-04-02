import os
import sys

from config.config import GenPipelineSettings

import logging

from src.pipeline.generative_pipeline import GenPipeline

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
        settings = GenPipelineSettings()
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error {e}")
        return

    file_log_path = os.path.join(settings.pipeline_store_path, "gen_pipeline.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    # Create pipeline
    pipeline = GenPipeline(
        # Required
        models_to_use=settings.models_to_use,
        store_path=settings.pipeline_store_path,
        device=settings.devices[0] if cuda_is_available() else "cpu",
        embeddings_folder=settings.embeddings_folder,
    )

    # Run it
    pipeline.begin()
    print("All done.")

    return


if __name__ == "__main__":
    main()

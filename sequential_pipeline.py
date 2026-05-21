import os
import sys

from config.config import PipelineSettings

import logging

os.environ["PERCEIVER_MEM_EFF_ATTN"] = "false"

from src.pipeline.pipeline import Pipeline

from dotenv import load_dotenv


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
        settings = PipelineSettings().model_dump()
        settings["device"] = settings["devices"][0]
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error {e}")
        return

    file_log_path = os.path.join(settings["pipeline_store_path"], "pipeline.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    # Create pipeline
    pipeline = Pipeline(**settings)

    # Run it
    pipeline.begin()
    print("All done.")

    return


if __name__ == "__main__":
    main()

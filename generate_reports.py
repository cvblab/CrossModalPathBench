import os
import sys

from config.config import GenPipelineSettings

import logging

from src.pipeline.generative_pipeline import GenPipeline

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
        gen_settings = GenPipelineSettings().model_dump()
        gen_settings["device"] = gen_settings["devices"][0]
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error {e}")
        return

    file_log_path = os.path.join(
        gen_settings["pipeline_store_path"], "gen_pipeline.log"
    )
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    # Create pipeline
    pipeline = GenPipeline(**gen_settings)

    # Run it
    pipeline.begin()
    print("All done.")

    return


if __name__ == "__main__":
    main()

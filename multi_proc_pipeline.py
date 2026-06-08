import sys
import os
import logging
import torch.multiprocessing as torch_mp

# Third-party logging patch
import multiprocessing_logging

if __name__ == "__main__":
    # Set multiprocessing context
    try:
        torch_mp.set_start_method("spawn")
    except RuntimeError:
        pass  # TODO: Handle cases where it might be set already by another library

    torch_mp.set_sharing_strategy("file_system")

    # Import logic inside so child processes won't execute this block, saving them from CUDA pollution
    from config.config import MultiProcPipelineSettings
    from src.pipeline.mp_pipeline import MultiProcessPipeline

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Parse arguments
    try:
        mp_settings = MultiProcPipelineSettings().model_dump()
        logging.info("Arguments correctly parsed")
    except Exception as e:
        logging.critical(f"Configuration error: {e}")
        sys.exit(1)  # Stop execution if config is invalid

    # Attach file and mp wrapper
    file_log_path = os.path.join(mp_settings["pipeline_store_path"], "mp_pipeline.log")
    file_handler = logging.FileHandler(file_log_path)
    logging.getLogger().addHandler(file_handler)

    # Wraps the root logger's handlers to be multi-process safe
    multiprocessing_logging.install_mp_handler(logging.getLogger())

    # Run pipeline
    mpp = MultiProcessPipeline(**mp_settings)
    mpp.begin()
    print("All done.")

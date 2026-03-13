from dotenv import load_dotenv
import sys
from pathlib import Path

# Adjust path
sys.path.append(str(Path(__file__).parent.parent))

from config.config import PipelineSettings


def test_pipeline():

    # Try to make a pipeline with .env
    PipelineSettings()


load_dotenv()

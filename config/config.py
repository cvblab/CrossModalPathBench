from pathlib import Path
from torchvision import transforms

# Add Root Dir for correct relative imports
ROOT_DIR = Path(__file__).parent.parent
DATA_PATH = Path(__file__).parent.parent.parent

# GDC URLs
GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data/"
GDC_DOWNLOAD_HEADERS = {"Content-Type": "application/json"}

# Paths
COORDS_PATH = DATA_PATH / "NAS_Data" / "Coords"
EMBEDDING_PATH = DATA_PATH / "NAS_Data" / "Embeddings" / "KEEP"
WSI_INFO = ROOT_DIR / "data" / "wsi_info.csv"
WSI_REPORTS = ROOT_DIR / "data" / "wsi_reports.csv"

# References for the models
KEEP_REFERENCE = "Astaxanthin/KEEP"

# Model weights path
WSI_LLAVA_WEIGHTS = "/workspace/CPath_LLM_Weights/wsi-llava-v1.5-7b-14"

# Model dictionary
MODEL_DICT = {"keep": KEEP_REFERENCE, "wsi_llava": WSI_LLAVA_WEIGHTS}

KEEP_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(size=224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(224, 224)),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

# CLIP encoder of WSI-LLaVa works with 336x336 patch size
WSI_LLAVA_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize(size=336, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(336, 336)),
    ]
)

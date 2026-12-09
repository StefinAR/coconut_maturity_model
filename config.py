
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Roboflow configuration
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
MODEL_ID = "coconut-maturity-detection-awpj0/1"

# Project directories
IMAGE_DIR = BASE_DIR / "images"
RESULT_DIR = BASE_DIR / "results"

# Default image
DEFAULT_IMAGE = IMAGE_DIR / "image.png"

# Create result directory if missing
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Prediction settings
CONFIDENCE_THRESHOLD = 0.5

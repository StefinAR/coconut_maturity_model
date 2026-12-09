import os
import cv2

from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# Load environment variables
load_dotenv()

API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not API_KEY:
    raise ValueError("Roboflow API key not found!")

# Initialize Roboflow client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)

MODEL_ID = "coconut-maturity-detection-awpj0/1"

# Image path
image_path = "images/image.png"

# Run inference
result = CLIENT.infer(
    image_path,
    model_id=MODEL_ID
)

print("\nCOCONUT MATURITY DETECTION")
print("-------------------------")

# Read image
image = cv2.imread(image_path)

# Process predictions
for prediction in result.get("predictions", []):

    label = prediction["class"]
    confidence = prediction["confidence"]

    x = prediction["x"]
    y = prediction["y"]
    width = prediction["width"]
    height = prediction["height"]

    # Calculate bounding box coordinates
    x1 = int(x - width / 2)
    y1 = int(y - height / 2)
    x2 = int(x + width / 2)
    y2 = int(y + height / 2)

    print(f"Maturity: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")

    # Draw bounding box
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        f"{label}: {confidence * 100:.1f}%",
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# Save output
os.makedirs("results", exist_ok=True)

cv2.imwrite("results/detection.jpg", image)

print("\nResult saved to results/detection.jpg")

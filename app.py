
import cv2
from inference_sdk import (
    InferenceHTTPClient,
    InferenceConfiguration
)

from config import (
    ROBOFLOW_API_KEY,
    ROBOFLOW_API_URL,
    MODEL_ID,
    DEFAULT_IMAGE,
    RESULT_DIR
)


# ==========================================
# 1. Initialize Roboflow
# ==========================================

if not ROBOFLOW_API_KEY:
    raise ValueError("Roboflow API key is missing!")

CLIENT = InferenceHTTPClient(
    api_url=ROBOFLOW_API_URL,
    api_key=ROBOFLOW_API_KEY
).configure(
    InferenceConfiguration(
        api_key_transport="header"
    )
)


# ==========================================
# 2. Load Coconut Image
# ==========================================

image = cv2.imread(str(DEFAULT_IMAGE))

if image is None:
    raise FileNotFoundError(
        f"Cannot load image: {DEFAULT_IMAGE}"
    )

print("\nImage loaded successfully!")


# ==========================================
# 3. Run AI Inference
# ==========================================

print("Analyzing coconut...")

result = CLIENT.infer(
    str(DEFAULT_IMAGE),
    model_id=MODEL_ID
)

predictions = result.get("predictions", [])
inference_time = result.get("time", 0)


# ==========================================
# 4. Display Results
# ==========================================

print("\n" + "=" * 45)
print("       COCONUT MATURITY DETECTION")
print("=" * 45)

print(f"Inference Time : {inference_time * 1000:.2f} ms")
print(f"Total Detections: {len(predictions)}")

if not predictions:

    print("\nNo coconut detected.")

else:

    for index, prediction in enumerate(predictions, 1):

        label = prediction["class"]
        confidence = prediction["confidence"]

        print(f"\nCoconut {index}")
        print("-" * 30)

        print(f"Maturity Stage : {label}")
        print(f"Confidence     : {confidence * 100:.2f}%")

        # Bounding box coordinates
        x = prediction["x"]
        y = prediction["y"]
        w = prediction["width"]
        h = prediction["height"]

        x1 = max(0, int(x - w / 2))
        y1 = max(0, int(y - h / 2))
        x2 = min(image.shape[1] - 1, int(x + w / 2))
        y2 = min(image.shape[0] - 1, int(y + h / 2))

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 200, 0),
            3
        )

        # Display label
        text = f"{label}: {confidence * 100:.2f}%"

        cv2.putText(
            image,
            text,
            (x1, max(y1 - 12, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 0),
            2
        )


# ==========================================
# 5. Save Detection Image
# ==========================================

RESULT_DIR.mkdir(parents=True, exist_ok=True)

output_path = RESULT_DIR / "detection.jpg"

success = cv2.imwrite(str(output_path), image)

if not success:
    raise IOError("Could not save detection image!")


# ==========================================
# 6. Final Output
# ==========================================

print("\n" + "=" * 45)
print("              FINAL RESULT")
print("=" * 45)

if predictions:
    for prediction in predictions:
        print(
            f"Prediction : {prediction['class']}"
        )
        print(
            f"Confidence : {prediction['confidence'] * 100:.2f}%"
        )
else:
    print("Prediction : No coconut detected")

print(f"\nSaved Image : {output_path}")
print("=" * 45)
print("Detection completed successfully!")

import cv2

from preprocessing import preprocess_image
from feature_extraction import extract_features
from normalization import normalize_features
from scoring import (
    calculate_eye_comfort_score,
    IDEAL_VALUES,
    COMFORT_RANGES
)


# Load image
image = cv2.imread("sample.jpg")

if image is None:
    print("Image not found!")

else:
    processed = preprocess_image(image)

    features = extract_features(processed["resized"])
    normalized = normalize_features(features)
    score = calculate_eye_comfort_score(normalized)

    print("\nEYE COMFORT ANALYSIS")
    print("--------------------")

    for feature, value in normalized.items():
        low, high = COMFORT_RANGES[feature]
        status = "OK " if low <= value <= high else "OUT"

        print(
            f"{feature:22s} {value:6.1f}   "
            f"ideal {IDEAL_VALUES[feature]:5.1f}   "
            f"range {low:5.1f}-{high:5.1f}   [{status}]"
        )

    print("\nEye Comfort Score :", round(score, 1))

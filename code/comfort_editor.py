"""Heuristic eye-comfort image enhancement.

This module does not claim to medically prevent or treat digital eye strain.
It applies project-defined image adjustments based on the same visual features
used by the predictor, then the resulting image can be re-analyzed.
"""

import cv2
import numpy as np

from feature_extraction import extract_features
from scoring import RAW_COMFORT_TARGETS


def _clip_uint8(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def _adjust_brightness(image, current, target):
    """Shift luminance toward the project target without changing hue much."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    delta = float(target) - float(current)
    # Limit each pass so the result stays natural.
    delta = float(np.clip(delta, -45, 45))
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + delta, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _adjust_contrast(image, current, target):
    """Compress or gently expand contrast around the image mean."""
    current = max(float(current), 1e-6)
    ratio = float(target) / current
    # Avoid dramatic changes.
    ratio = float(np.clip(ratio, 0.72, 1.28))
    mean = image.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    adjusted = (image.astype(np.float32) - mean) * ratio + mean
    return _clip_uint8(adjusted)


def _reduce_blue(image, current, target):
    """Reduce excessive blue-channel intensity while preserving other colors."""
    image_f = image.astype(np.float32)
    excess = max(0.0, float(current) - float(target))
    # At most a 35% reduction of the excess in one pass.
    reduction = min(0.35, excess / max(float(current), 1.0))
    blue = image_f[:, :, 0]
    # Move blue toward the mean of red/green rather than simply subtracting blue.
    neutral = (image_f[:, :, 1] + image_f[:, :, 2]) / 2.0
    image_f[:, :, 0] = blue * (1.0 - reduction) + neutral * reduction
    return _clip_uint8(image_f)


def _adjust_saturation(image, current, target):
    """Move HSV saturation toward the comfort target."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    current = max(float(current), 1e-6)
    factor = float(target) / current
    factor = float(np.clip(factor, 0.65, 1.30))
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _soften_details(image, current_sharpness, current_clutter, target_sharpness, target_clutter):
    """Apply mild smoothing when sharpness/clutter are excessive."""
    sharp_ratio = float(current_sharpness) / max(float(target_sharpness), 1.0)
    clutter_ratio = float(current_clutter) / max(float(target_clutter), 0.1)

    if sharp_ratio <= 1.15 and clutter_ratio <= 1.15:
        return image, False

    # Start with a very mild Gaussian blur. Escalate only when the image is far
    # above the heuristic comfort targets.
    if sharp_ratio > 3.0 or clutter_ratio > 2.5:
        kernel = (7, 7)
        sigma = 1.25
    elif sharp_ratio > 1.8 or clutter_ratio > 1.7:
        kernel = (5, 5)
        sigma = 0.9
    else:
        kernel = (3, 3)
        sigma = 0.55

    return cv2.GaussianBlur(image, kernel, sigma), True


def apply_eye_comfort_edit(image, max_passes=2):
    """Apply project-defined heuristic edits and return edited image + report.

    The image is re-measured after each pass. Only features above the comfortable
    range are actively corrected; values already inside the range are preserved.
    """
    if image is None:
        raise ValueError("Input image is empty.")

    edited = image.copy()
    changes = []
    before = extract_features(edited)

    for _ in range(max(1, int(max_passes))):
        features = extract_features(edited)
        changed_this_pass = False

        # Correct excessive brightness/contrast first because these affect the
        # perceived strength of subsequent operations.
        ideal, low, high = RAW_COMFORT_TARGETS["Brightness"]
        if features["Brightness"] > high or features["Brightness"] < low:
            edited = _adjust_brightness(edited, features["Brightness"], ideal)
            changed_this_pass = True
            if not any(item.startswith("Brightness") for item in changes):
                changes.append("Brightness adjusted toward the comfort target")

        ideal, low, high = RAW_COMFORT_TARGETS["Contrast"]
        if features["Contrast"] > high:
            edited = _adjust_contrast(edited, features["Contrast"], ideal)
            changed_this_pass = True
            if not any(item.startswith("Contrast") for item in changes):
                changes.append("Contrast softened toward the comfort target")

        features = extract_features(edited)

        ideal, low, high = RAW_COMFORT_TARGETS["Blue Light Intensity"]
        if features["Blue Light Intensity"] > high:
            edited = _reduce_blue(edited, features["Blue Light Intensity"], ideal)
            changed_this_pass = True
            if not any(item.startswith("Excess blue") for item in changes):
                changes.append("Excess blue-channel intensity reduced")

        ideal, low, high = RAW_COMFORT_TARGETS["Saturation"]
        if features["Saturation"] > high or features["Saturation"] < low:
            edited = _adjust_saturation(edited, features["Saturation"], ideal)
            changed_this_pass = True
            if not any(item.startswith("Saturation") for item in changes):
                changes.append("Saturation adjusted toward the comfort target")

        features = extract_features(edited)
        ideal_s, low_s, high_s = RAW_COMFORT_TARGETS["Sharpness"]
        ideal_c, low_c, high_c = RAW_COMFORT_TARGETS["Visual Clutter"]
        if features["Sharpness"] > high_s or features["Visual Clutter"] > high_c:
            edited, did_blur = _soften_details(
                edited,
                features["Sharpness"],
                features["Visual Clutter"],
                ideal_s,
                ideal_c,
            )
            if did_blur:
                changed_this_pass = True
                if not any(item.startswith("Excessive sharpness") for item in changes):
                    changes.append("Excessive sharpness/detail softened")

        if not changed_this_pass:
            break

    after = extract_features(edited)

    if not changes:
        changes.append("No strong correction was required; image was already within the heuristic comfort ranges")

    return edited, {
        "before_features": before,
        "after_features": after,
        "changes": changes,
    }

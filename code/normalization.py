# Project-defined (minimum, maximum) raw range of every feature.
# Sharpness maximum raised from 1000 to 2000 so that very sharp images
# no longer all saturate at 100 (a 512x512 photo easily exceeds 1000).
FEATURE_RANGES = {
    "Brightness": (0, 255),
    "Contrast": (0, 128),
    "Blue Light Intensity": (0, 255),
    "Saturation": (0, 255),
    "Sharpness": (0, 2000),
    "Visual Clutter": (0, 100)
}


def normalize(value, minimum, maximum):
    """
    Converts a value into a 0-100 scale.
    """

    # Prevent division by zero
    if maximum == minimum:
        return 50

    normalized = ((value - minimum) / (maximum - minimum)) * 100

    # Keep the result between 0 and 100
    normalized = max(0, min(100, normalized))

    return normalized


def normalize_features(features):

    normalized_features = {}

    # Project-defined ranges
    normalized_features["Brightness"] = normalize(
        features["Brightness"], *FEATURE_RANGES["Brightness"]
    )

    normalized_features["Contrast"] = normalize(
        features["Contrast"], *FEATURE_RANGES["Contrast"]
    )

    normalized_features["Blue Light Intensity"] = normalize(
        features["Blue Light Intensity"], *FEATURE_RANGES["Blue Light Intensity"]
    )

    normalized_features["Saturation"] = normalize(
        features["Saturation"], *FEATURE_RANGES["Saturation"]
    )

    normalized_features["Sharpness"] = normalize(
        features["Sharpness"], *FEATURE_RANGES["Sharpness"]
    )

    normalized_features["Visual Clutter"] = normalize(
        features["Visual Clutter"], *FEATURE_RANGES["Visual Clutter"]
    )

    return normalized_features

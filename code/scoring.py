from normalization import normalize, FEATURE_RANGES

# ----------------------------------------------------------------
# Eye-comfort reference values (heuristic targets, not clinically
# validated). Defined in RAW units, exactly as extract_features()
# returns them, so they are easy to read and tune.
#
# Format: feature -> (ideal, comfortable_low, comfortable_high)
# ----------------------------------------------------------------
RAW_COMFORT_TARGETS = {
    "Brightness":           (120, 100, 140),
    "Contrast":             (50,   40,  60),
    "Blue Light Intensity": (90,   70, 110),
    "Saturation":           (80,   60, 100),
    "Sharpness":            (250, 100, 400),
    "Visual Clutter":       (5,     3,   8)     # edge density in %
}

# The same targets converted to the normalized 0-100 scale
# (derived automatically from normalization.FEATURE_RANGES).
IDEAL_VALUES = {}
COMFORT_RANGES = {}

for _name, (_ideal, _low, _high) in RAW_COMFORT_TARGETS.items():
    _min, _max = FEATURE_RANGES[_name]
    IDEAL_VALUES[_name] = normalize(_ideal, _min, _max)
    COMFORT_RANGES[_name] = (
        normalize(_low, _min, _max),
        normalize(_high, _min, _max)
    )

# How many normalized points outside the comfortable range it takes
# for a feature's comfort to fall from 80 to 0 (smaller = stricter).
FALLOFF = 30


def calculate_eye_comfort_score(features):
    """
    Calculate Eye Comfort Score from normalized features.
    All feature values should be between 0 and 100.
    """

    # Feature weights
    brightness_weight = 0.20
    contrast_weight = 0.20
    blue_light_weight = 0.20
    saturation_weight = 0.15
    sharpness_weight = 0.15
    clutter_weight = 0.10

    def comfort(name):
        # Convert a feature value into a "comfort" value (0-100).
        #   - exactly at the ideal value           -> 100
        #   - at the edge of the comfortable range ->  80
        #   - beyond the range it drops quickly    ->   0 after FALLOFF points
        # Too dark / too dull is penalised just like too bright.
        ideal = IDEAL_VALUES[name]
        low, high = COMFORT_RANGES[name]
        value = features[name]

        if low <= value <= high:
            half_width = max(ideal - low, high - ideal)
            return 100 - 20 * (abs(value - ideal) / half_width)

        outside = (low - value) if value < low else (value - high)
        return max(0, 80 - (outside / FALLOFF) * 80)

    brightness_score = comfort("Brightness")
    contrast_score = comfort("Contrast")
    blue_light_score = comfort("Blue Light Intensity")
    saturation_score = comfort("Saturation")
    sharpness_score = comfort("Sharpness")
    clutter_score = comfort("Visual Clutter")

    eye_comfort_score = (
        brightness_score * brightness_weight +
        contrast_score * contrast_weight +
        blue_light_score * blue_light_weight +
        saturation_score * saturation_weight +
        sharpness_score * sharpness_weight +
        clutter_score * clutter_weight
    )

    # Keep score between 0 and 100
    eye_comfort_score = max(0, min(100, eye_comfort_score))

    return eye_comfort_score

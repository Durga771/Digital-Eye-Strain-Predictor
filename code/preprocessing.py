import cv2


def preprocess_image(image):
    """
    Performs basic preprocessing for the
    Digital Eye Strain Predictor.
    """

    # -----------------------------
    # 1. Check image
    # -----------------------------
    if image is None:
        return None

    # -----------------------------
    # 2. Resize image
    # -----------------------------
    resized = cv2.resize(image, (512, 512))

    # -----------------------------
    # 3. Convert to RGB
    # -----------------------------
    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    # -----------------------------
    # 4. Convert to Grayscale
    # -----------------------------
    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    # -----------------------------
    # 5. Convert to HSV
    # -----------------------------
    hsv = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2HSV
    )

    # -----------------------------
    # 6. Noise Reduction
    # -----------------------------
    blur = cv2.GaussianBlur(
        resized,
        (5, 5),
        0
    )

    # Return all processed images
    return {
        "resized": resized,
        "rgb": rgb,
        "gray": gray,
        "hsv": hsv,
        "blur": blur
    }
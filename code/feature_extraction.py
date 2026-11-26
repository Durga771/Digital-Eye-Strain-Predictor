import cv2
import numpy as np


def extract_features(image):

    # Convert image to required color spaces
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 1. Brightness
    brightness = np.mean(gray)

    # 2. Contrast
    contrast = np.std(gray)

    # 3. Blue Light Intensity
    blue_channel = image[:, :, 0]
    blue_light = np.mean(blue_channel)

    # 4. Saturation
    saturation = np.mean(hsv[:, :, 1])

    # 5. Sharpness
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    # 6. Visual Clutter / Edge Density
    edges = cv2.Canny(gray, 100, 200)
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.shape[0] * edges.shape[1]

    edge_density = (edge_pixels / total_pixels) * 100

    # Store all features
    features = {
        "Brightness": brightness,
        "Contrast": contrast,
        "Blue Light Intensity": blue_light,
        "Saturation": saturation,
        "Sharpness": sharpness,
        "Visual Clutter": edge_density
    }

    return features
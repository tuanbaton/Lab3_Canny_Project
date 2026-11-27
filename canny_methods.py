"""Cac phuong phap phat hien bien Canny."""

import cv2
from skimage import feature, img_as_float

from config import GAUSSIAN_KERNEL, GAUSSIAN_SIGMA, CANNY_LOW, CANNY_HIGH


def canny_opencv(gray, low=CANNY_LOW, high=CANNY_HIGH,
                 sigma=GAUSSIAN_SIGMA):
    """Phat hien bien bang OpenCV sau khi lam tron Gaussian."""
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, sigma)
    return cv2.Canny(blurred, low, high)


def canny_scikit_image(gray, low=CANNY_LOW / 255.0, high=CANNY_HIGH / 255.0,
                       sigma=GAUSSIAN_SIGMA):
    """Phat hien bien bang scikit-image.

    Scikit-image dung nguong chuan hoa trong [0, 1] nen ngon ngu tuong duong
    voi nguong OpenCV (0-255) la nguong / 255. Mac dinh dung cung sigma va cung
    nguong voi OpenCV de hai ket qua duoc so sanh cong bang.
    """
    gray_float = img_as_float(gray)
    return feature.canny(
        gray_float,
        sigma=sigma,
        low_threshold=low,
        high_threshold=high,
    )

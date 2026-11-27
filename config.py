"""Cau hinh dung chung cho project Lab 3 - Canny."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "images"
OUTPUT_DIR = BASE_DIR / "ket_qua_canny"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PREFERRED_NAMES = ["image.jpg", "images (1).jpg", "images (2).jpg", "images (4).jpg",
                   "shapes_test.png"]

# Tham so Canny mac dinh cho OpenCV.
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.4
CANNY_LOW = 50
CANNY_HIGH = 150


def ensure_project_directories():
    """Tao cac thu muc dau vao va dau ra neu chung chua ton tai."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

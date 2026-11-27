"""Cac tien ich tim, doc va luu anh."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from config import IMAGE_DIR, IMAGE_EXTENSIONS, OUTPUT_DIR, PREFERRED_NAMES


def find_images():
    """Tim anh trong images/, uu tien cac ten anh duoc quy dinh."""
    if not IMAGE_DIR.exists():
        return []

    all_images = sorted(
        (
            path for path in IMAGE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )
    preferred = [IMAGE_DIR / name for name in PREFERRED_NAMES if (IMAGE_DIR / name).is_file()]
    preferred_names = {path.name for path in preferred}
    # Anh uu tien duoc dung lam anh chinh; cac anh con lai van duoc xu ly o Phan 3.
    return preferred + [path for path in all_images if path.name not in preferred_names]


def read_image(path):
    """Doc anh mau va tra ve ca anh goc (BGR) va anh xam."""
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"[Loi] Khong doc duoc anh: {path}")
        return None, None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


def save_figure(fig, filename):
    """Luu va dong mot matplotlib figure trong thu muc ket qua."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_image(image, filename):
    """Luu mot anh ket qua; bao loi neu OpenCV khong ghi duoc tep."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Khong the ghi anh ket qua: {output_path}")
    return output_path

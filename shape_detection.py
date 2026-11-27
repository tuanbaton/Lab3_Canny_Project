"""Morphology, tim contour va nhan dang hinh dang co ban."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, CANNY_LOW, CANNY_HIGH
from image_utils import read_image, save_figure, save_image
from canny_methods import canny_opencv


def classify_shape(contour):
    """Phan loai tam giac, tu giac, ngu giac, hinh tron, da giac."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return "Khong xac dinh"

    approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
    vertices = len(approx)

    if vertices == 3:
        return "Tam giac"
    if vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(h) if h else 0
        return "Hinh vuong" if 0.90 <= ratio <= 1.10 else "Hinh chu nhat"

    area = cv2.contourArea(contour)
    circularity = (4.0 * 3.141592653589793 * area) / (perimeter * perimeter)
    if vertices == 5:
        return "Ngu giac"
    if vertices >= 6 and circularity >= 0.80:
        return "Hinh tron"
    if vertices >= 6:
        return "Da giac"
    return "Khong xac dinh"


def contours_and_shapes(image_path, prefix="04", title="4/4"):
    """Chay Canny, Morphological Closing, tim contour va phan loai."""
    print(f"\n[{title}] Canny, Morphology va nhan dang hinh dang ({Path(image_path).name})...")
    image, gray = read_image(image_path)
    if image is None:
        return

    edges = canny_opencv(gray, CANNY_LOW, CANNY_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    contour_image = image.copy()
    shape_image = image.copy()
    found_shapes = []
    ignored = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 150:
            ignored += 1
            continue

        shape = classify_shape(contour)
        if shape == "Khong xac dinh":
            ignored += 1
            continue

        x, y, w, h = cv2.boundingRect(contour)
        approx = cv2.approxPolyDP(
            contour, 0.025 * cv2.arcLength(contour, True), True
        )
        cv2.drawContours(contour_image, [contour], -1, (0, 255, 0), 2)
        cv2.drawContours(shape_image, [approx], -1, (0, 255, 0), 2)
        cv2.putText(
            shape_image, shape, (x, max(y - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA
        )
        found_shapes.append((shape, round(area, 1)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(edges, cmap="gray")
    axes[0].set_title("Canh Canny")
    axes[1].imshow(cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Duong vien contour")
    axes[2].imshow(cv2.cvtColor(shape_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title("Nhan dang hinh dang")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, f"{prefix}_contour_va_nhan_dang_hinh_dang.png")

    save_image(edges, f"{prefix}_canny.png")
    save_image(closed, f"{prefix}_morphology_close.png")
    save_image(contour_image, f"{prefix}_contours.png")
    save_image(shape_image, f"{prefix}_nhan_dang_hinh_dang.png")

    print("\nKet qua nhan dang hinh dang:")
    if found_shapes:
        for shape, area in found_shapes:
            print(f"- {shape}: dien tich = {area}")
    else:
        print("- Khong phat hien duoc hinh co ban ro rang trong anh nay.")
    print(f"- So contour bo qua (nho/khong phu hop): {ignored}")
    if prefix == "04":
        print("- Luu y: Anh phong canh tu nhien khong phai bo du lieu hinh hoc; "
              "cac 'hinh' tim duoc thuong chi la duong bo song/may, khong dang tin.")

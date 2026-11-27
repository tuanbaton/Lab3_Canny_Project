import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt

from config import OUTPUT_DIR, CANNY_LOW, CANNY_HIGH, GAUSSIAN_SIGMA
from image_utils import read_image, save_figure, save_image
from canny_methods import canny_opencv, canny_scikit_image


def compare_libraries(image_path):
    """So sanh ket qua Canny cua OpenCV va Scikit-image."""
    print("\n[1/4] So sanh OpenCV va Scikit-image...")
    image, gray = read_image(image_path)
    if image is None:
        return

    edges_cv = canny_opencv(gray)
    edges_sk = canny_scikit_image(gray)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Anh xam")
    axes[1].imshow(edges_cv, cmap="gray")
    axes[1].set_title("Canny - OpenCV")
    axes[2].imshow(edges_sk, cmap="gray")
    axes[2].set_title("Canny - Scikit-image (cung nguong/sigma)")
    for ax in axes:
        ax.axis("off")
    save_figure(fig, "01_so_sanh_thu_vien.png")
    save_image(edges_cv, "01_canny_opencv.png")
    save_image(edges_sk.astype(np.uint8) * 255, "01_canny_scikit_image.png")
    print(f"  OpenCV        : {int(np.count_nonzero(edges_cv))} pixel bien")
    print(f"  Scikit-image  : {int(np.count_nonzero(edges_sk))} pixel bien "
          f"(cung sigma={GAUSSIAN_SIGMA}, nguong {CANNY_LOW}/{CANNY_HIGH} quy ve [0,1])")
    print("[Hoan tat] Da so sanh hai thu vien.")


def compare_parameters(image_path):
    """So sanh ket qua voi ba bo sigma va nguong Canny."""
    print("\n[2/4] So sanh cac bo tham so Canny...")
    _, gray = read_image(image_path)
    if gray is None:
        return

    configs = [(0.5, 30, 80), (1.0, 50, 150), (2.0, 100, 200)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Anh xam")
    axes[0].axis("off")

    for index, (sigma, low, high) in enumerate(configs, start=1):
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        edges = cv2.Canny(blurred, low, high)
        axes[index].imshow(edges, cmap="gray")
        axes[index].set_title(f"Sigma={sigma}, Low={low}, High={high}")
        axes[index].axis("off")
        save_image(edges, f"02_tham_so_{index}.png")

    save_figure(fig, "02_so_sanh_tham_so.png")
    print("[Hoan tat] Da luu ket qua tham so.")


def test_multiple_images(image_paths):
    """Xu ly tung anh, tinh ti le pixel bien va xuat bang thong ke CSV."""
    print("\n[3/4] Ap dung Canny cho nhieu anh...")
    if not image_paths:
        print("[Loi] Khong tim thay anh trong thu muc images.")
        return

    rows = []
    for index, image_path in enumerate(image_paths, start=1):
        image, gray = read_image(image_path)
        if image is None:
            continue

        edges = canny_opencv(gray, CANNY_LOW, CANNY_HIGH)
        edge_pixels = int(np.count_nonzero(edges))
        total_pixels = int(edges.size)
        edge_percent = edge_pixels / total_pixels * 100
        stem = image_path.stem

        save_image(edges, f"03_canny_{stem}.png")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Anh goc: {image_path.name}")
        axes[1].imshow(gray, cmap="gray")
        axes[1].set_title("Anh xam")
        axes[2].imshow(edges, cmap="gray")
        axes[2].set_title(f"Canny ({CANNY_LOW}, {CANNY_HIGH})")
        for ax in axes:
            ax.axis("off")
        save_figure(fig, f"03_so_sanh_{stem}.png")

        brightness = float(gray.mean())
        if edge_percent < 2:
            comment = "Ít pixel cạnh được phát hiện"
        elif edge_percent < 10:
            comment = "Lượng cạnh phát hiện ở mức vừa"
        else:
            comment = "Nhiều pixel cạnh, ảnh có nhiều chi tiết/kết cấu"
        if brightness < 40:
            comment += "; ảnh rất tối nên ngưỡng 50/150 bỏ sót gần hết biên"

        rows.append({
            "image": image_path.name,
            "width": gray.shape[1],
            "height": gray.shape[0],
            "edge_pixels": edge_pixels,
            "total_pixels": total_pixels,
            "edge_percent": round(edge_percent, 4),
            "mean_brightness": round(brightness, 1),
            "comment": comment,
        })
        print(f"\nAnh {index}: {image_path.name}")
        print(f"  Kich thuoc: {gray.shape[1]} x {gray.shape[0]}")
        print(f"  So pixel canh: {edge_pixels}")
        print(f"  Ti le pixel canh: {edge_percent:.2f}%")
        print(f"  Do sang trung binh: {brightness:.1f}/255")
        print(f"  Nhan xet: {comment}")

    if rows:
        csv_path = OUTPUT_DIR / "03_danh_gia_cac_anh.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("\n[Hoan tat] Da xu ly cac anh cho Phan 3.")

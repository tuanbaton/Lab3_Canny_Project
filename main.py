"""Diem khoi chay va dieu phoi cac phan cua Lab 3."""

from config import BASE_DIR, IMAGE_DIR, OUTPUT_DIR, ensure_project_directories
from image_utils import find_images
from experiments import compare_libraries, compare_parameters, test_multiple_images
from shape_detection import contours_and_shapes


def main():
    """Chay lan luot cac thi nghiem Canny tren bo anh dau vao."""
    ensure_project_directories()

    print("=" * 55)
    print("LAB 3 - CANNY EDGE DETECTOR")
    print("=" * 55)
    print(f"Thu muc project : {BASE_DIR}")
    print(f"Thu muc anh     : {IMAGE_DIR}")
    print(f"Thu muc ket qua : {OUTPUT_DIR}")

    image_paths = find_images()
    if not image_paths:
        print("\n[Can bo sung du lieu] Khong tim thay anh trong thu muc images/.")
        print("Hay sao chep anh JPG, PNG, BMP, TIFF hoac WEBP vao images/.")
        return

    print("\nDanh sach anh duoc chon:")
    for path in image_paths:
        print(f"  - {path.name}")

    main_image = image_paths[0]
    print(f"\nAnh chinh cho phan 1, 2 va 4: {main_image.name}")

    # Phan 1: So sanh OpenCV va Scikit-image.
    compare_libraries(main_image)

    # Phan 2: Khao sat anh huong cua cac bo tham so.
    compare_parameters(main_image)

    # Phan 3: Chay Canny tren tung anh va xuat bang CSV.
    test_multiple_images(image_paths)

    # Phan 4: Morphology, contour va nhan dang hinh dang.
    contours_and_shapes(main_image)

    # Phan 4b: anh hinh hoc tong hop de kiem chung bo nhan dang hinh dang.
    shapes_image = IMAGE_DIR / "shapes_test.png"
    if shapes_image.is_file():
        contours_and_shapes(shapes_image, prefix="04b", title="4b/4")

    print("\n" + "=" * 55)
    print("DA HOAN TAT CHUONG TRINH")
    print(f"Ket qua duoc luu tai: {OUTPUT_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()

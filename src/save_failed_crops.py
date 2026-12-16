
import csv
import cv2
import numpy as np

from pathlib import Path


ANNOTATION_PATH = Path(
    "data/WFLW/WFLW_annotations/"
    "list_98pt_rect_attr_train_test/"
    "list_98pt_rect_attr_test.txt"
)

IMAGES_ROOT = Path("data/WFLW/WFLW_images")
CSV_PATH = Path("results/crop_landmark_comparison.csv")
OUTPUT_DIR = Path("results/debug_crop_mediapipe")

PADDING_RATIO = 0.2


def main():

    # Read failed images from evaluation CSV
    with CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    failed_images = [
        row["image"]
        for row in rows
        if row["mp_status"] == "no_face"
    ]

    # Select the last 10 failures in CSV order
    selected_images = failed_images[-10:]

    # Read WFLW annotations
    annotations = {}

    with ANNOTATION_PATH.open("r") as f:
        for line in f:
            values = line.strip().split()
            annotations[values[-1]] = values

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved = 0

    for image_name in selected_images:

        values = annotations[image_name]

        image_path = IMAGES_ROOT / image_name
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_name}")
            continue

        # Ground-truth bounding box
        x_min, y_min, x_max, y_max = map(
            float, values[196:200]
        )

        height, width = image.shape[:2]

        bbox_width = x_max - x_min
        bbox_height = y_max - y_min

        padding_x = bbox_width * PADDING_RATIO
        padding_y = bbox_height * PADDING_RATIO

        crop_x_min = max(
            0, int(np.floor(x_min - padding_x))
        )
        crop_y_min = max(
            0, int(np.floor(y_min - padding_y))
        )

        crop_x_max = min(
            width, int(np.ceil(x_max + padding_x))
        )
        crop_y_max = min(
            height, int(np.ceil(y_max + padding_y))
        )

        crop = image[
            crop_y_min:crop_y_max,
            crop_x_min:crop_x_max
        ]

        if crop.size == 0:
            print(f"Empty crop: {image_name}")
            continue

        # Preserve original filename
        output_path = OUTPUT_DIR / (
            Path(image_name).stem + "_crop.jpg"
        )

        cv2.imwrite(str(output_path), crop)

        saved += 1
        print(f"Saved: {output_path}")

    print(f"\nSaved {saved}/{len(selected_images)} crops.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

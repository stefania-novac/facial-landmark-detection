
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import random

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANNOTATIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "WFLW"
    / "WFLW_annotations"
    / "list_98pt_rect_attr_train_test"
    / "list_98pt_rect_attr_test.txt"
)

IMAGES_DIR = (
    PROJECT_ROOT
    / "data"
    / "WFLW"
    / "WFLW_images"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"

PADDING_RATIO = 0.2

# Choose a random test image
RANDOM_SEED = 6


def crop_face(image, bbox, padding_ratio):
    x_min, y_min, x_max, y_max = bbox

    width = x_max - x_min
    height = y_max - y_min

    pad_x = width * padding_ratio
    pad_y = height * padding_ratio

    crop_x_min = max(0, int(x_min - pad_x))
    crop_y_min = max(0, int(y_min - pad_y))
    crop_x_max = min(image.shape[1], int(x_max + pad_x))
    crop_y_max = min(image.shape[0], int(y_max + pad_y))

    crop = image[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

    return crop, (crop_x_min, crop_y_min, crop_x_max, crop_y_max)


def main():
    random.seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Read annotations
    with open(ANNOTATIONS_PATH, "r") as file:
        annotations = file.readlines()

    # Select a random image
    annotation = random.choice(annotations)
    values = annotation.strip().split()

    # Ground-truth bounding box
    bbox = list(map(float, values[196:200]))

    # Image path
    image_relative_path = values[-1]
    image_path = IMAGES_DIR / image_relative_path

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Generate crop
    crop, crop_bbox = crop_face(image, bbox, PADDING_RATIO)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    x_min, y_min, x_max, y_max = map(int, bbox)
    crop_x_min, crop_y_min, crop_x_max, crop_y_max = crop_bbox

    # Draw bounding boxes
    image_with_boxes = image_rgb.copy()

    # Ground-truth face bounding box
    cv2.rectangle(
        image_with_boxes,
        (x_min, y_min),
        (x_max, y_max),
        (0, 255, 0),
        2
    )

    # Padded crop region
    cv2.rectangle(
        image_with_boxes,
        (crop_x_min, crop_y_min),
        (crop_x_max, crop_y_max),
        (255, 0, 0),
        2
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].imshow(image_with_boxes)
    axes[0].set_title("Original image")
    axes[0].axis("off")

    axes[0].plot([], [], color="green", label="Ground-truth bounding box")
    axes[0].plot([], [], color="red", label=f"Padded crop (padding={PADDING_RATIO})")
    axes[0].legend(loc="upper right")

    axes[1].imshow(crop_rgb)
    axes[1].set_title("Crop used for landmark estimation")
    axes[1].axis("off")

    fig.suptitle(
        f"WFLW crop visualization — padding ratio = {PADDING_RATIO}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / "crop_visualization07.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Image: {image_relative_path}")
    print(f"Padding ratio: {PADDING_RATIO}")
    print(f"Saved visualization to: {output_path}")


if __name__ == "__main__":
    main()

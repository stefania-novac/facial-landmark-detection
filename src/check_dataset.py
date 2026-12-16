from pathlib import Path

annotation_path = Path(
    "data/WFLW/WFLW_annotations/"
    "list_98pt_rect_attr_train_test/"
    "list_98pt_rect_attr_test.txt"
)

images_root = Path("data/WFLW/WFLW_images")

missing = []
total = 0

with annotation_path.open("r") as f:
    for line_no, line in enumerate(f, 1):
        values = line.split()
        image_relative_path = values[-1]

        image_path = images_root / image_relative_path

        total += 1

        if not image_path.is_file():
            missing.append(image_relative_path)

print(f"Total annotations: {total}")
print(f"Missing images: {len(missing)}")

for path in missing[:10]:
    print(path)

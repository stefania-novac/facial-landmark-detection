
import csv
import cv2
import dlib
import mediapipe as mp
import numpy as np

from pathlib import Path

from landmark_mapping import (
    wflw_98_to_68,
    mediapipe_468_to_68
)


ANNOTATION_PATH = Path(
    "data/WFLW/WFLW_annotations/"
    "list_98pt_rect_attr_train_test/"
    "list_98pt_rect_attr_test.txt"
)

IMAGES_ROOT = Path("data/WFLW/WFLW_images")
DLIB_MODEL_PATH = Path(
    "models/shape_predictor_68_face_landmarks.dat"
)

RESULTS_DIR = Path("results")
PADDING_VALUES = [0.2, 0.6]

MIN_DETECTION_CONFIDENCE = 0.2
MAX_NUM_FACES = 10


def calculate_iou(box_a, box_b):
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection = (
        max(0, x_right - x_left) *
        max(0, y_bottom - y_top)
    )

    area_a = (
        (box_a[2] - box_a[0]) *
        (box_a[3] - box_a[1])
    )
    area_b = (
        (box_b[2] - box_b[0]) *
        (box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def crop_face(image, bbox, padding):
    height, width = image.shape[:2]

    x_min, y_min, x_max, y_max = bbox

    pad_x = (x_max - x_min) * padding
    pad_y = (y_max - y_min) * padding

    crop_x_min = max(0, int(np.floor(x_min - pad_x)))
    crop_y_min = max(0, int(np.floor(y_min - pad_y)))
    crop_x_max = min(width, int(np.ceil(x_max + pad_x)))
    crop_y_max = min(height, int(np.ceil(y_max + pad_y)))

    crop = image[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

    crop_bbox = np.array([
        x_min - crop_x_min,
        y_min - crop_y_min,
        x_max - crop_x_min,
        y_max - crop_y_min
    ], dtype=np.float32)

    return crop, crop_bbox, (crop_x_min, crop_y_min)


def calculate_nme(gt, prediction, indices=None):
    if indices is None:
        indices = np.arange(68)

    distances = np.linalg.norm(
        gt[indices] - prediction[indices],
        axis=1
    )

    interocular = np.linalg.norm(gt[36] - gt[45])

    if interocular == 0:
        return None

    return float(np.mean(distances) / interocular)


def calculate_metrics(gt, prediction):
    return {
        "overall": calculate_nme(gt, prediction),
        "inner": calculate_nme(
            gt, prediction, np.arange(17, 68)
        )
    }


def predict_dlib(crop, crop_bbox, predictor):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    x_min, y_min, x_max, y_max = crop_bbox

    rectangle = dlib.rectangle(
        int(np.floor(x_min)),
        int(np.floor(y_min)),
        int(np.ceil(x_max)),
        int(np.ceil(y_max))
    )

    landmarks = predictor(gray, rectangle)

    return np.array([
        [landmarks.part(i).x, landmarks.part(i).y]
        for i in range(68)
    ], dtype=np.float32)


def predict_mediapipe(crop, crop_bbox, face_mesh):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    faces = results.multi_face_landmarks or []

    if not faces:
        return None, 0

    height, width = crop.shape[:2]

    best_iou = 0.0
    best_points = None

    for face in faces:
        points = np.array([
            [lm.x * width, lm.y * height]
            for lm in face.landmark[:468]
        ], dtype=np.float32)

        detected_bbox = (
            points[:, 0].min(),
            points[:, 1].min(),
            points[:, 0].max(),
            points[:, 1].max()
        )

        iou = calculate_iou(crop_bbox, detected_bbox)

        if iou > best_iou:
            best_iou = iou
            best_points = points

    if best_iou <= 0:
        return None, len(faces)

    return mediapipe_468_to_68(best_points), len(faces)


def main():
    with ANNOTATION_PATH.open("r") as f:
        annotations = [
            line.strip().split()
            for line in f
        ]

    predictor = dlib.shape_predictor(str(DLIB_MODEL_PATH))
    mp_face_mesh = mp.solutions.face_mesh

    # Rezultatele sunt indexate după calea imaginii.
    results = {}

    for padding in PADDING_VALUES:
        print(f"\n--- Padding {padding:.1f} ---")

        results[padding] = {}

        detected = 0
        no_face = 0
        association_failed = 0

        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=MAX_NUM_FACES,
            refine_landmarks=True,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE
        )

        try:
            for index, values in enumerate(annotations):
                relative_path = values[-1]
                image_path = IMAGES_ROOT / relative_path

                image = cv2.imread(str(image_path))
                if image is None:
                    continue

                bbox = np.array(
                    values[196:200], dtype=np.float32
                )

                gt_98 = np.array(
                    values[:196], dtype=np.float32
                ).reshape(98, 2)

                gt_68 = wflw_98_to_68(gt_98)

                crop, crop_bbox, origin = crop_face(
                    image, bbox, padding
                )

                if crop.size == 0:
                    continue

                gt_crop = gt_68.copy()
                gt_crop[:, 0] -= origin[0]
                gt_crop[:, 1] -= origin[1]

                dlib_prediction = predict_dlib(
                    crop, crop_bbox, predictor
                )

                dlib_metrics = calculate_metrics(
                    gt_crop, dlib_prediction
                )

                mp_prediction, num_faces = predict_mediapipe(
                    crop, crop_bbox, face_mesh
                )

                if mp_prediction is None:
                    if num_faces == 0:
                        no_face += 1
                    else:
                        association_failed += 1
                else:
                    mp_metrics = calculate_metrics(
                        gt_crop, mp_prediction
                    )

                    if mp_metrics["overall"] is not None:
                        detected += 1

                        results[padding][relative_path] = {
                            "mp_overall": mp_metrics["overall"],
                            "mp_inner": mp_metrics["inner"],
                            "dlib_overall": dlib_metrics["overall"],
                            "dlib_inner": dlib_metrics["inner"]
                        }

                if (index + 1) % 500 == 0:
                    print(f"Processed {index + 1}/2500")

        finally:
            face_mesh.close()

        print(f"Detected: {detected}")
        print(f"No face: {no_face}")
        print(f"Association failed: {association_failed}")

    # Imaginile detectate cu succes la AMBELE padding-uri.
    common_images = sorted(
        set(results[0.2].keys()) &
        set(results[0.6].keys())
    )

    print(f"\nCommon images: {len(common_images)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Rezultate individuale pentru imaginile comune.
    per_image_path = RESULTS_DIR / "padding_common_per_image.csv"

    with per_image_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "padding",
                "mp_overall_nme",
                "mp_inner_nme",
                "dlib_overall_nme",
                "dlib_inner_nme"
            ]
        )
        writer.writeheader()

        for image in common_images:
            for padding in PADDING_VALUES:
                values = results[padding][image]

                writer.writerow({
                    "image": image,
                    "padding": padding,
                    "mp_overall_nme": values["mp_overall"],
                    "mp_inner_nme": values["mp_inner"],
                    "dlib_overall_nme": values["dlib_overall"],
                    "dlib_inner_nme": values["dlib_inner"]
                })

    # Sumar comparativ.
    summary_path = RESULTS_DIR / "padding_common_summary.csv"

    metrics = [
        "mp_overall",
        "mp_inner",
        "dlib_overall",
        "dlib_inner"
    ]

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "padding",
                "common_images",
                "metric",
                "mean",
                "std"
            ]
        )
        writer.writeheader()

        for padding in PADDING_VALUES:
            for metric in metrics:
                values = [
                    results[padding][image][metric]
                    for image in common_images
                ]

                writer.writerow({
                    "padding": padding,
                    "common_images": len(common_images),
                    "metric": metric,
                    "mean": np.mean(values),
                    "std": np.std(values)
                })

                print(
                    f"Padding {padding:.1f} | {metric}: "
                    f"{np.mean(values) * 100:.2f}%"
                )

    print("\nResults saved:")
    print(per_image_path)
    print(summary_path)


if __name__ == "__main__":
    main()

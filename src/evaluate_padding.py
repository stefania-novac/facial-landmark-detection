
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


# Paths
ANNOTATION_PATH = Path(
    "data/WFLW/WFLW_annotations/"
    "list_98pt_rect_attr_train_test/"
    "list_98pt_rect_attr_test.txt"
)

IMAGES_ROOT = Path("data/WFLW/WFLW_images")

DLIB_MODEL_PATH = Path(
    "models/shape_predictor_68_face_landmarks.dat"
)

RESULTS_PATH = Path("results/padding_comparison.csv")


# Experiment configuration
PADDING_VALUES = np.round(
    np.arange(0.1, 1.0, 0.1), 2
)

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


def crop_face(image, bbox, padding_ratio):

    height, width = image.shape[:2]

    x_min, y_min, x_max, y_max = bbox

    bbox_width = x_max - x_min
    bbox_height = y_max - y_min

    padding_x = bbox_width * padding_ratio
    padding_y = bbox_height * padding_ratio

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

    crop_bbox = np.array([
        x_min - crop_x_min,
        y_min - crop_y_min,
        x_max - crop_x_min,
        y_max - crop_y_min
    ], dtype=np.float32)

    return crop, crop_bbox, (crop_x_min, crop_y_min)


def calculate_nme(ground_truth, prediction, indices=None):

    if indices is None:
        indices = np.arange(68)

    distances = np.linalg.norm(
        ground_truth[indices] - prediction[indices],
        axis=1
    )

    interocular_distance = np.linalg.norm(
        ground_truth[36] - ground_truth[45]
    )

    if interocular_distance == 0:
        return None

    return np.mean(distances) / interocular_distance


def calculate_metrics(ground_truth, prediction):

    return {
        "overall_nme": calculate_nme(
            ground_truth, prediction
        ),
        "inner_face_nme": calculate_nme(
            ground_truth, prediction,
            np.arange(17, 68)
        )
    }


def predict_dlib(crop, crop_bbox, predictor):

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY
    )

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

    rgb_crop = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_crop)

    faces = results.multi_face_landmarks or []

    if not faces:
        return None, 0, 0.0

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
        return None, len(faces), best_iou

    return (
        mediapipe_468_to_68(best_points),
        len(faces),
        best_iou
    )


def summarize(values):

    if not values:
        return None, None

    return (
        float(np.mean(values)),
        float(np.std(values))
    )


def main():

    with ANNOTATION_PATH.open("r") as f:
        annotations = [
            line.strip().split()
            for line in f
        ]

    total_images = len(annotations)

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dlib_predictor = dlib.shape_predictor(
        str(DLIB_MODEL_PATH)
    )

    mp_face_mesh = mp.solutions.face_mesh

    fieldnames = [
        "padding",
        "total_images",
        "mp_detected",
        "mp_no_face",
        "mp_association_failed",
        "mp_detection_rate",
        "mp_mean_iou",
        "dlib_valid",
        "mp_valid",
        "common_valid",
        "dlib_all_overall_nme_mean",
        "dlib_all_overall_nme_std",
        "dlib_all_inner_nme_mean",
        "dlib_all_inner_nme_std",
        "mp_all_overall_nme_mean",
        "mp_all_overall_nme_std",
        "mp_all_inner_nme_mean",
        "mp_all_inner_nme_std",
        "dlib_common_overall_nme_mean",
        "dlib_common_overall_nme_std",
        "dlib_common_inner_nme_mean",
        "dlib_common_inner_nme_std",
        "mp_common_overall_nme_mean",
        "mp_common_overall_nme_std",
        "mp_common_inner_nme_mean",
        "mp_common_inner_nme_std"
    ]

    with RESULTS_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        csv.DictWriter(
            f, fieldnames=fieldnames
        ).writeheader()

    for padding in PADDING_VALUES:

        print(f"\n--- Padding: {padding:.2f} ---")

        counts = {
            "detected": 0,
            "no_face": 0,
            "association_failed": 0
        }

        iou_values = []

        dlib_all = {
            "overall": [],
            "inner": []
        }

        mp_all = {
            "overall": [],
            "inner": []
        }

        dlib_common = {
            "overall": [],
            "inner": []
        }

        mp_common = {
            "overall": [],
            "inner": []
        }

        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=MAX_NUM_FACES,
            refine_landmarks=True,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE
        )

        try:

            for index, values in enumerate(annotations):

                image_path = IMAGES_ROOT / values[-1]

                image = cv2.imread(str(image_path))

                if image is None:
                    continue

                bbox = np.array(
                    values[196:200],
                    dtype=np.float32
                )

                gt_98 = np.array(
                    values[:196],
                    dtype=np.float32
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

                # DLIB
                dlib_prediction = predict_dlib(
                    crop, crop_bbox, dlib_predictor
                )

                dlib_result = calculate_metrics(
                    gt_crop, dlib_prediction
                )

                if dlib_result["overall_nme"] is not None:
                    dlib_all["overall"].append(
                        dlib_result["overall_nme"]
                    )
                    dlib_all["inner"].append(
                        dlib_result["inner_face_nme"]
                    )

                # MEDIAPIPE
                mp_prediction, num_faces, best_iou = (
                    predict_mediapipe(
                        crop, crop_bbox, face_mesh
                    )
                )

                if mp_prediction is None:

                    if num_faces == 0:
                        counts["no_face"] += 1
                    else:
                        counts["association_failed"] += 1

                else:

                    counts["detected"] += 1
                    iou_values.append(best_iou)

                    mp_result = calculate_metrics(
                        gt_crop, mp_prediction
                    )

                    if mp_result["overall_nme"] is not None:

                        mp_all["overall"].append(
                            mp_result["overall_nme"]
                        )
                        mp_all["inner"].append(
                            mp_result["inner_face_nme"]
                        )

                        dlib_common["overall"].append(
                            dlib_result["overall_nme"]
                        )
                        dlib_common["inner"].append(
                            dlib_result["inner_face_nme"]
                        )

                        mp_common["overall"].append(
                            mp_result["overall_nme"]
                        )
                        mp_common["inner"].append(
                            mp_result["inner_face_nme"]
                        )

                if (index + 1) % 500 == 0:
                    print(
                        f"Processed {index + 1}/{total_images}"
                    )

        finally:
            face_mesh.close()

        detected = counts["detected"]

        detection_rate = detected / total_images * 100

        mean_iou = (
            float(np.mean(iou_values))
            if iou_values else None
        )

        row = {
            "padding": padding,
            "total_images": total_images,
            "mp_detected": detected,
            "mp_no_face": counts["no_face"],
            "mp_association_failed": counts["association_failed"],
            "mp_detection_rate": detection_rate,
            "mp_mean_iou": mean_iou,
            "dlib_valid": len(dlib_all["overall"]),
            "mp_valid": len(mp_all["overall"]),
            "common_valid": len(mp_common["overall"])
        }

        for method, data in [
            ("dlib_all", dlib_all),
            ("mp_all", mp_all),
            ("dlib_common", dlib_common),
            ("mp_common", mp_common)
        ]:

            for metric, key in [
                ("overall_nme", "overall"),
                ("inner_nme", "inner")
            ]:

                mean, std = summarize(data[key])

                row[f"{method}_{metric}_mean"] = mean
                row[f"{method}_{metric}_std"] = std

        with RESULTS_PATH.open(
            "a", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames
            )
            writer.writerow(row)

        print(f"Detection rate: {detection_rate:.2f}%")
        print(f"Mean IoU: {mean_iou}")
        print(f"DLIB NME: {row['dlib_common_overall_nme_mean']}")
        print(f"MP NME: {row['mp_common_overall_nme_mean']}")
        print(f"Common valid: {row['common_valid']}")

    print("\n--- EXPERIMENT COMPLETED ---")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

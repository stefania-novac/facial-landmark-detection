
import cv2
import dlib
import mediapipe as mp
import numpy as np
import csv

from pathlib import Path

from landmark_mapping import (
    wflw_98_to_68,
    mediapipe_468_to_68
)

from evaluation import (
    calculate_nme,
    calculate_nme_per_region,
    calculate_nme_inner_face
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

RESULTS_PATH = Path("results/crop_landmark_comparison.csv")

PADDING_RATIO = 0.2

# Initialize models
dlib_predictor = dlib.shape_predictor(str(DLIB_MODEL_PATH))

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.2
)


def calculate_iou(box_a, box_b):
    """
    Calculate Intersection over Union between two boxes.

    Boxes use the format:
    (x_min, y_min, x_max, y_max).
    """

    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])

    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    intersection_area = intersection_width * intersection_height

    area_a = (
        (box_a[2] - box_a[0]) *
        (box_a[3] - box_a[1])
    )

    area_b = (
        (box_b[2] - box_b[0]) *
        (box_b[3] - box_b[1])
    )

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def crop_face(image, bbox, padding_ratio=PADDING_RATIO):
    """
    Crop the face region using the WFLW ground-truth bounding box,
    expanded by a fixed padding ratio.

    Returns:
        crop: cropped image
        crop_origin: (x_min, y_min) in original image coordinates
        crop_bbox: ground-truth bbox in crop coordinates
    """

    image_height, image_width = image.shape[:2]

    x_min, y_min, x_max, y_max = bbox

    bbox_width = x_max - x_min
    bbox_height = y_max - y_min

    padding_x = bbox_width * padding_ratio
    padding_y = bbox_height * padding_ratio

    crop_x_min = max(0, int(np.floor(x_min - padding_x)))
    crop_y_min = max(0, int(np.floor(y_min - padding_y)))

    crop_x_max = min(image_width, int(np.ceil(x_max + padding_x)))
    crop_y_max = min(image_height, int(np.ceil(y_max + padding_y)))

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

    return crop, (crop_x_min, crop_y_min), crop_bbox


def predict_dlib_landmarks(crop, predictor, crop_bbox):
    """
    Predict 68 facial landmarks using the WFLW ground-truth
    bounding box within the crop.
    """

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    x_min, y_min, x_max, y_max = crop_bbox

    face_rect = dlib.rectangle(
        int(np.floor(x_min)),
        int(np.floor(y_min)),
        int(np.ceil(x_max)),
        int(np.ceil(y_max))
    )

    landmarks = predictor(gray, face_rect)

    points = np.array([
        [landmarks.part(i).x, landmarks.part(i).y]
        for i in range(68)
    ], dtype=np.float32)

    return points


def predict_mediapipe_landmarks(crop, face_mesh, crop_bbox):
    """
    Detect faces using MediaPipe and select the face
    with the highest IoU against the WFLW ground-truth bbox.

    Returns:
        points: selected face landmarks (468, 2), or None
        num_faces: number of detected faces
        best_iou: IoU of the selected face
    """

    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb_crop)

    detected_faces = results.multi_face_landmarks or []

    num_faces = len(detected_faces)

    if num_faces == 0:
        return None, 0, 0.0

    height, width = crop.shape[:2]

    best_face = None
    best_iou = 0.0

    for face_landmarks in detected_faces:

        points = np.array([
            [
                landmark.x * width,
                landmark.y * height
            ]
            for landmark in face_landmarks.landmark[:468]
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
            best_face = points

    if best_face is None:
        return None, num_faces, best_iou

    return best_face, num_faces, best_iou


def convert_to_original_coordinates(points, crop_origin):
    """
    Convert landmark coordinates from crop space
    to original image space.
    """

    x_offset, y_offset = crop_origin

    original_points = points.copy()

    original_points[:, 0] += x_offset
    original_points[:, 1] += y_offset

    return original_points


def print_metrics(name, ground_truth, prediction):
    """
    Print overall, regional and inner-face NME.
    """

    nme = calculate_nme(ground_truth, prediction)

    regions = calculate_nme_per_region(
        ground_truth,
        prediction
    )

    inner_face_nme = calculate_nme_inner_face(
        ground_truth,
        prediction
    )

    print(f"\n{name}")

    print(f"Overall NME: {nme:.4f} ({nme * 100:.2f}%)")

    print("\nRegional NME:")

    for region, value in regions.items():
        print(f"  {region}: {value:.4f} ({value * 100:.2f}%)")

    print(
        f"Inner-face NME: "
        f"{inner_face_nme:.4f} ({inner_face_nme * 100:.2f}%)"
    )

FAILURE_THRESHOLD = 0.10

def get_metrics(ground_truth, prediction):
    """Calculate all landmark evaluation metrics."""

    overall_nme = calculate_nme(
        ground_truth, prediction
    )

    metrics = {
        "overall_nme": overall_nme,
        "inner_face_nme": calculate_nme_inner_face(
            ground_truth, prediction
        ),
        "failure_rate": float(overall_nme > FAILURE_THRESHOLD)
    }

    regional = calculate_nme_per_region(
        ground_truth, prediction
    )

    for region, value in regional.items():
        metrics[f"{region}_nme"] = value

    return metrics


def create_result_row(image_name):
    """Initialize a result row for one image."""

    return {
        "image": image_name,
        "dlib_status": "not_processed",
        "mp_status": "not_processed",
        "mp_faces_detected": 0,
        "mp_iou": None,
        "dlib_error": None,
        "mp_error": None
    }


def calculate_summary(rows, metric_names):
    """Calculate mean and standard deviation for each metric."""

    summary = []

    for algorithm in ("dlib", "mp"):

        for subset_name in ("all_valid", "common"):

            if subset_name == "all_valid":
                selected = [
                    row for row in rows
                    if row[f"{algorithm}_status"] == "ok"
                ]
            else:
                selected = [
                    row for row in rows
                    if row["dlib_status"] == "ok"
                    and row["mp_status"] == "ok"
                ]

            for metric in metric_names:

                values = np.array([
                    row[f"{algorithm}_{metric}"]
                    for row in selected
                ], dtype=np.float64)

                if len(values) == 0:
                    mean = None
                    std = None
                else:
                    mean = float(np.mean(values))
                    std = float(np.std(values))

                summary.append({
                    "algorithm": algorithm,
                    "subset": subset_name,
                    "metric": metric,
                    "valid_images": len(values),
                    "mean": mean,
                    "std": std
                })

    return summary

def calculate_ced(rows):
    """Calculate CED for all valid predictions and common subset."""

    ced_results = []

    thresholds = np.arange(0.0, 0.101, 0.001)

    for algorithm in ("dlib", "mp"):

        for subset_name in ("all_valid", "common"):

            if subset_name == "all_valid":
                selected = [
                    row for row in rows
                    if row[f"{algorithm}_status"] == "ok"
                ]
            else:
                selected = [
                    row for row in rows
                    if row["dlib_status"] == "ok"
                    and row["mp_status"] == "ok"
                ]

            errors = np.array([
                row[f"{algorithm}_overall_nme"]
                for row in selected
            ], dtype=np.float64)

            if len(errors) == 0:
                continue

            for threshold in thresholds:

                ced_value = np.mean(errors <= threshold)

                ced_results.append({
                    "algorithm": algorithm,
                    "subset": subset_name,
                    "threshold": float(threshold),
                    "ced": float(ced_value),
                    "ced_percentage": float(ced_value * 100),
                    "valid_images": len(errors)
                })

    return ced_results

def save_ced_results(ced_results):

    ced_path = RESULTS_PATH.with_name(
        "crop_landmark_ced.csv"
    )

    with ced_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "algorithm",
                "subset",
                "threshold",
                "ced",
                "ced_percentage",
                "valid_images"
            ]
        )

        writer.writeheader()
        writer.writerows(ced_results)

    print(f"CED results saved to: {ced_path}")

def save_results(rows, summary):
    """Save individual and aggregated results to CSV."""

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = RESULTS_PATH.with_name(
        "crop_landmark_summary.csv"
    )

    # Individual results
    fieldnames = list(dict.fromkeys(
        key
        for row in rows
        for key in row.keys()
    ))

    with RESULTS_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # Aggregated results
    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "algorithm",
                "subset",
                "metric",
                "valid_images",
                "mean",
                "std"
            ]
        )

        writer.writeheader()
        writer.writerows(summary)

    print(f"\nIndividual results saved to: {RESULTS_PATH}")
    print(f"Summary saved to: {summary_path}")

def main():

    rows = []

    metric_names = [
        "overall_nme",
        "face_contour_nme",
        "eyebrows_nme",
        "nose_nme",
        "eyes_nme",
        "mouth_nme",
        "inner_face_nme",
        "failure_rate"
    ]

    try:
        with ANNOTATION_PATH.open("r") as f:

            annotations = f.readlines()

        total_images = len(annotations)

        print(f"Total test images: {total_images}")
        print(f"Crop padding: {PADDING_RATIO * 100:.0f}%")
        print("Starting landmark evaluation...\n")

        for index, line in enumerate(annotations):

            values = line.strip().split()

            if len(values) < 207:
                print(f"Skipping invalid annotation at line {index + 1}")
                continue

            image_name = values[-1]
            row = create_result_row(image_name)

            try:
                # Load image
                image_path = IMAGES_ROOT / image_name
                image = cv2.imread(str(image_path))

                if image is None:
                    raise FileNotFoundError(
                        f"Could not read image: {image_path}"
                    )

                # Read ground-truth bounding box
                bbox = np.array(
                    values[196:200],
                    dtype=np.float32
                )

                # Create crop
                crop, origin, crop_bbox = crop_face(
                    image,
                    bbox
                )

                if crop.size == 0:
                    raise ValueError("Generated crop is empty.")

                # Ground-truth landmarks: 98 -> 68
                gt_98 = np.array(
                    values[:196],
                    dtype=np.float32
                ).reshape(98, 2)

                gt_68 = wflw_98_to_68(gt_98)

                # ---------------------------------
                # DLIB
                # ---------------------------------

                try:
                    dlib_points = predict_dlib_landmarks(
                        crop,
                        dlib_predictor,
                        crop_bbox
                    )

                    dlib_points = convert_to_original_coordinates(
                        dlib_points,
                        origin
                    )

                    dlib_metrics = get_metrics(
                        gt_68,
                        dlib_points
                    )

                    row["dlib_status"] = "ok"

                    for metric, value in dlib_metrics.items():
                        row[f"dlib_{metric}"] = float(value)

                except Exception as error:
                    row["dlib_status"] = "error"
                    row["dlib_error"] = str(error)

                # ---------------------------------
                # MEDIAPIPE
                # ---------------------------------

                try:
                    mp_points_468, num_faces, best_iou = (
                        predict_mediapipe_landmarks(
                            crop,
                            face_mesh,
                            crop_bbox
                        )
                    )

                    row["mp_faces_detected"] = num_faces
                    row["mp_iou"] = float(best_iou)

                    if mp_points_468 is None:

                        if num_faces == 0:
                            row["mp_status"] = "no_face"
                        else:
                            row["mp_status"] = "association_failed"

                    else:
                        mp_points = mediapipe_468_to_68(
                            mp_points_468
                        )

                        mp_points = convert_to_original_coordinates(
                            mp_points,
                            origin
                        )

                        mp_metrics = get_metrics(
                            gt_68,
                            mp_points
                        )

                        row["mp_status"] = "ok"

                        for metric, value in mp_metrics.items():
                            row[f"mp_{metric}"] = float(value)

                except Exception as error:
                    row["mp_status"] = "error"
                    row["mp_error"] = str(error)

            except Exception as error:
                row["dlib_status"] = "image_error"
                row["mp_status"] = "image_error"
                row["dlib_error"] = str(error)

            rows.append(row)

            # Progress
            if (index + 1) % 50 == 0 or index + 1 == total_images:

                dlib_success = sum(
                    r["dlib_status"] == "ok"
                    for r in rows
                )

                mp_success = sum(
                    r["mp_status"] == "ok"
                    for r in rows
                )

                print(
                    f"Processed {index + 1}/{total_images} | "
                    f"dlib valid: {dlib_success} | "
                    f"MediaPipe valid: {mp_success}"
                )

        # ---------------------------------
        # SUMMARY
        # ---------------------------------

        summary = calculate_summary(
            rows,
            metric_names
        )

        ced_results = calculate_ced(rows)

        save_results(rows, summary)
        save_ced_results(ced_results)

        print("\n--- FINAL RESULTS ---")

        for algorithm in ("dlib", "mp"):

            valid = sum(
                row[f"{algorithm}_status"] == "ok"
                for row in rows
            )

            print(
                f"{algorithm.upper()}: "
                f"{valid}/{len(rows)} valid predictions"
            )

        print("\n--- SUMMARY ---")

        for item in summary:

            if item["metric"] != "overall_nme":
                continue

            mean = item["mean"]
            std = item["std"]

            if mean is None:
                continue

            print(
                f"{item['algorithm'].upper()} | "
                f"{item['subset']} | "
                f"N={item['valid_images']} | "
                f"NME={mean:.4f} | "
                f"STD={std:.4f}"
            )

    finally:
        face_mesh.close()

if __name__ == "__main__":
    main()

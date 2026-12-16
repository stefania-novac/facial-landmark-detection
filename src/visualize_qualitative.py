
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


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ANNOTATION_PATH = Path(
    "data/WFLW/WFLW_annotations/"
    "list_98pt_rect_attr_train_test/"
    "list_98pt_rect_attr_test.txt"
)

IMAGES_ROOT = Path("data/WFLW/WFLW_images")

DLIB_MODEL_PATH = Path(
    "models/shape_predictor_68_face_landmarks.dat"
)

CSV_PATH = Path("results/crop_landmark_comparison.csv")

OUTPUT_DIR = Path("results/qualitative")

PADDING_RATIO = 0.2

IMAGES_PER_CATEGORY = 10

# Visualization settings
TARGET_HEIGHT = 1600
HEADER_HEIGHT = 120
SEPARATOR_WIDTH = 25

# Colors (BGR)
GT_COLOR = (0, 255, 0)
DLIB_COLOR = (0, 0, 255)
MP_COLOR = (255, 100, 0)


# --------------------------------------------------
# INITIALIZE MODELS
# --------------------------------------------------

dlib_predictor = dlib.shape_predictor(
    str(DLIB_MODEL_PATH)
)

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.2
)


# --------------------------------------------------
# CROP
# --------------------------------------------------

def crop_face(image, bbox):

    image_height, image_width = image.shape[:2]

    x_min, y_min, x_max, y_max = bbox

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
        image_width, int(np.ceil(x_max + padding_x))
    )

    crop_y_max = min(
        image_height, int(np.ceil(y_max + padding_y))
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

    origin = (crop_x_min, crop_y_min)

    return crop, origin, crop_bbox


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

def predict_dlib(crop, crop_bbox):

    gray = cv2.cvtColor(
        crop, cv2.COLOR_BGR2GRAY
    )

    x_min, y_min, x_max, y_max = crop_bbox

    face_rect = dlib.rectangle(
        int(np.floor(x_min)),
        int(np.floor(y_min)),
        int(np.ceil(x_max)),
        int(np.ceil(y_max))
    )

    landmarks = dlib_predictor(
        gray, face_rect
    )

    return np.array([
        [landmarks.part(i).x, landmarks.part(i).y]
        for i in range(68)
    ], dtype=np.float32)


def predict_mediapipe(crop, crop_bbox):

    rgb_crop = cv2.cvtColor(
        crop, cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb_crop)

    detected_faces = results.multi_face_landmarks or []

    if not detected_faces:
        return None

    height, width = crop.shape[:2]

    best_face = None
    best_iou = 0.0

    x_min, y_min, x_max, y_max = crop_bbox

    for face in detected_faces:

        points = np.array([
            [
                landmark.x * width,
                landmark.y * height
            ]
            for landmark in face.landmark[:468]
        ], dtype=np.float32)

        detected_bbox = (
            points[:, 0].min(),
            points[:, 1].min(),
            points[:, 0].max(),
            points[:, 1].max()
        )

        ix1 = max(x_min, detected_bbox[0])
        iy1 = max(y_min, detected_bbox[1])
        ix2 = min(x_max, detected_bbox[2])
        iy2 = min(y_max, detected_bbox[3])

        intersection = (
            max(0, ix2 - ix1) *
            max(0, iy2 - iy1)
        )

        area_gt = (
            (x_max - x_min) *
            (y_max - y_min)
        )

        area_det = (
            (detected_bbox[2] - detected_bbox[0]) *
            (detected_bbox[3] - detected_bbox[1])
        )

        union = area_gt + area_det - intersection

        iou = intersection / union if union > 0 else 0

        if iou > best_iou:
            best_iou = iou
            best_face = points

    if best_face is None:
        return None

    return mediapipe_468_to_68(best_face)


# --------------------------------------------------
# LANDMARK VISUALIZATION
# --------------------------------------------------

CONNECTIONS = (
    [(i, i + 1) for i in range(16)]

    + [(i, i + 1) for i in range(17, 21)]
    + [(i, i + 1) for i in range(22, 26)]

    + [(i, i + 1) for i in range(27, 30)]
    + [(i, i + 1) for i in range(31, 35)]
    + [(30, 33)]

    + [(i, i + 1) for i in range(36, 41)]
    + [(41, 36)]
    + [(i, i + 1) for i in range(42, 47)]
    + [(47, 42)]

    + [(i, i + 1) for i in range(48, 59)]
    + [(59, 48)]

    + [(i, i + 1) for i in range(60, 67)]
    + [(67, 60)]
)


def draw_landmarks(image, points, color):

    result = image.copy()
    points = np.round(points).astype(int)

    for start, end in CONNECTIONS:

        cv2.line(
            result,
            tuple(points[start]),
            tuple(points[end]),
            color,
            1,
            cv2.LINE_AA
        )

    for point in points:

        cv2.circle(
            result,
            tuple(point),
            2,
            color,
            -1,
            cv2.LINE_AA
        )

    return result


# --------------------------------------------------
# PANEL CREATION
# --------------------------------------------------

def create_panel(image, title):

    header = np.full(
        (80, image.shape[1], 3),
        245,
        dtype=np.uint8
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1

    (text_width, text_height), _ = cv2.getTextSize(
        title,
        font,
        font_scale,
        thickness
    )

    text_x = max(
        15,
        (image.shape[1] - text_width) // 2
    )

    text_y = 55

    cv2.putText(
        header,
        title,
        (text_x, text_y),
        font,
        font_scale,
        (30, 30, 30),
        thickness,
        cv2.LINE_AA
    )

    return np.vstack([header, image])


def resize_panel(panel):

    scale = TARGET_HEIGHT / panel.shape[0]

    new_width = int(
        panel.shape[1] * scale
    )

    return cv2.resize(
        panel,
        (new_width, TARGET_HEIGHT),
        interpolation=cv2.INTER_CUBIC
    )


# --------------------------------------------------
# SELECT REPRESENTATIVE IMAGES
# --------------------------------------------------

def select_examples(rows):

    selected = {}
    used_images = set()

    common = [
        row for row in rows
        if row["dlib_status"] == "ok"
        and row["mp_status"] == "ok"
    ]

    # EASY: both methods perform well
    easy_candidates = sorted(
        common,
        key=lambda r: max(
            float(r["dlib_overall_nme"]),
            float(r["mp_overall_nme"])
        )
    )

    selected["easy"] = easy_candidates[:IMAGES_PER_CATEGORY]

    used_images.update(
        row["image"] for row in selected["easy"]
    )

    # MEDIAPIPE ADVANTAGE: MP performs much better than dlib
    mp_advantage_candidates = [
        row for row in common
        if row["image"] not in used_images
    ]

    mp_advantage_candidates.sort(
        key=lambda r:
            float(r["dlib_overall_nme"])
            - float(r["mp_overall_nme"]),
        reverse=True
    )

    selected["mp_advantage"] = (
        mp_advantage_candidates[:IMAGES_PER_CATEGORY]
    )

    used_images.update(
        row["image"] for row in selected["mp_advantage"]
    )

    # HARD: both methods perform poorly
    hard_candidates = [
        row for row in common
        if row["image"] not in used_images
    ]

    hard_candidates.sort(
        key=lambda r: (
            float(r["dlib_overall_nme"])
            + float(r["mp_overall_nme"])
        ) / 2,
        reverse=True
    )

    selected["hard"] = hard_candidates[:IMAGES_PER_CATEGORY]

    used_images.update(
        row["image"] for row in selected["hard"]
    )

    # MEDIAPIPE FAILURE: dlib succeeds, MP fails
    failure_candidates = [
        row for row in rows
        if row["dlib_status"] == "ok"
        and row["mp_status"] != "ok"
        and row["image"] not in used_images
    ]

    failure_candidates.sort(
        key=lambda r: float(r["dlib_overall_nme"])
    )

    selected["mp_failure"] = (
        failure_candidates[:IMAGES_PER_CATEGORY]
    )

    return selected


# --------------------------------------------------
# GENERATE COMPARISON IMAGE
# --------------------------------------------------

def visualize_example(category, index, row, annotations):

    image_name = row["image"]

    if image_name not in annotations:
        print(f"Annotation not found: {image_name}")
        return

    values = annotations[image_name]

    image_path = IMAGES_ROOT / image_name

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not load: {image_name}")
        return

    bbox = np.array(
        values[196:200],
        dtype=np.float32
    )

    gt_98 = np.array(
        values[:196],
        dtype=np.float32
    ).reshape(98, 2)

    gt_68 = wflw_98_to_68(gt_98)

    crop, origin, crop_bbox = crop_face(
        image, bbox
    )

    if crop.size == 0:
        print(f"Empty crop: {image_name}")
        return

    # Convert ground truth to crop coordinates
    gt_crop = gt_68.copy()

    gt_crop[:, 0] -= origin[0]
    gt_crop[:, 1] -= origin[1]

    # Predictions
    dlib_points = None
    mp_points = None

    if row["dlib_status"] == "ok":

        dlib_points = predict_dlib(
            crop, crop_bbox
        )

    if row["mp_status"] == "ok":

        mp_points = predict_mediapipe(
            crop, crop_bbox
        )

    # Ground Truth panel
    gt_image = draw_landmarks(
        crop, gt_crop, GT_COLOR
    )

    # dlib panel: GT + prediction
    dlib_image = draw_landmarks(
        crop, gt_crop, GT_COLOR
    )

    if dlib_points is not None:

        dlib_image = draw_landmarks(
            dlib_image, dlib_points, DLIB_COLOR
        )

    # MediaPipe panel: GT + prediction
    mp_image = draw_landmarks(
        crop, gt_crop, GT_COLOR
    )

    if mp_points is not None:

        mp_image = draw_landmarks(
            mp_image, mp_points, MP_COLOR
        )

    # NME values
    dlib_nme = (
        float(row["dlib_overall_nme"]) * 100
        if row["dlib_status"] == "ok"
        else None
    )

    mp_nme = (
        float(row["mp_overall_nme"]) * 100
        if row["mp_status"] == "ok"
        else None
    )

    dlib_title = (
        f"dlib | NME: {dlib_nme:.2f}%"
        if dlib_nme is not None
        else "dlib | No prediction"
    )

    mp_title = (
        f"MediaPipe | NME: {mp_nme:.2f}%"
        if mp_nme is not None
        else f"MediaPipe | {row['mp_status']}"
    )

    # Create three horizontal panels
    panels = [
        create_panel(gt_image, "Ground Truth"),
        create_panel(dlib_image, dlib_title),
        create_panel(mp_image, mp_title)
    ]

    resized_panels = [
        resize_panel(panel)
        for panel in panels
    ]

    separator = np.full(
        (TARGET_HEIGHT, SEPARATOR_WIDTH, 3),
        245,
        dtype=np.uint8
    )

    comparison = np.hstack([
        resized_panels[0],
        separator,
        resized_panels[1],
        separator,
        resized_panels[2]
    ])

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / f"{category}_{index}.png"

    cv2.imwrite(
        str(output_path),
        comparison
    )

    print(f"Saved: {output_path}")
    print(f"Image: {image_name}")
    print(
        f"Output dimensions: "
        f"{comparison.shape[1]} x {comparison.shape[0]}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    with CSV_PATH.open(
        "r", encoding="utf-8"
    ) as f:

        rows = list(csv.DictReader(f))

    # Read annotations and index by image path
    annotations = {}

    with ANNOTATION_PATH.open("r") as f:

        for line in f:

            values = line.strip().split()

            if len(values) >= 207:
                annotations[values[-1]] = values

    selected = select_examples(rows)

    print("\n--- SELECTED EXAMPLES ---")

    try:

        for category, examples in selected.items():

            print(f"\n--- {category.upper()} ---")

            if not examples:
                print("No examples found.")
                continue

            for index, row in enumerate(examples, start=1):

                print(
                    f"\n{category}_{index}: {row['image']}"
                )

                if row["dlib_status"] == "ok":

                    print(
                        "dlib NME:",
                        f"{float(row['dlib_overall_nme']) * 100:.2f}%"
                    )

                if row["mp_status"] == "ok":

                    print(
                        "MediaPipe NME:",
                        f"{float(row['mp_overall_nme']) * 100:.2f}%"
                    )

                visualize_example(
                    category,
                    index,
                    row,
                    annotations
                )

    finally:
        face_mesh.close()

    print("\nQualitative evaluation completed.")


if __name__ == "__main__":
    main()

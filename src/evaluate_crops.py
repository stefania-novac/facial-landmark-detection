
import cv2
import dlib
import mediapipe as mp
import numpy as np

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

PADDING_RATIO = 0.25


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


def main():

    try:
        # Read first test image
        with ANNOTATION_PATH.open("r") as f:
            values = f.readline().strip().split()

        bbox = np.array(
            values[196:200],
            dtype=np.float32
        )

        image_path = IMAGES_ROOT / values[-1]

        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        # Create crop
        crop, origin, crop_bbox = crop_face(
            image,
            bbox
        )

        if crop.size == 0:
            raise ValueError("Generated crop is empty.")

        # Ground-truth landmarks
        gt_98 = np.array(
            values[:196],
            dtype=np.float32
        ).reshape(98, 2)

        gt_68 = wflw_98_to_68(gt_98)

        # --- dlib ---
        dlib_points = predict_dlib_landmarks(
            crop,
            dlib_predictor,
            crop_bbox
        )

        dlib_points_original = convert_to_original_coordinates(
            dlib_points,
            origin
        )

        # --- MediaPipe ---
        mp_points_468, mp_num_faces, mp_best_iou = (
            predict_mediapipe_landmarks(
                crop,
                face_mesh,
                crop_bbox
            )
        )

        print(f"Image: {values[-1]}")

        print("\n--- Detection information ---")
        print(
            "dlib: Ground-truth bounding box supplied "
            "(face detection not performed)"
        )

        print(f"MediaPipe faces detected: {mp_num_faces}")

        if mp_points_468 is not None:
            print(f"Selected MediaPipe face IoU: {mp_best_iou:.4f}")
            mp_points = mediapipe_468_to_68(mp_points_468)

            mp_points_original = convert_to_original_coordinates(
                mp_points,
                origin
            )

        else:
            mp_points_original = None

            if mp_num_faces == 0:
                print("MediaPipe status: no_face")
            else:
                print("MediaPipe status: association_failed")

        # --- Evaluation ---
        print("\n--- Landmark evaluation ---")

        print_metrics(
            "DLIB",
            gt_68,
            dlib_points_original
        )

        if mp_points_original is not None:

            print_metrics(
                "MEDIAPIPE",
                gt_68,
                mp_points_original
            )

        else:
            print("\nMediaPipe: NME unavailable.")

        # --- Visualization ---
        visualization = image.copy()

        # Ground truth: green
        for x, y in gt_68:
            cv2.circle(
                visualization,
                (int(x), int(y)),
                2,
                (0, 255, 0),
                -1
            )

        # dlib: blue
        for x, y in dlib_points_original:
            cv2.circle(
                visualization,
                (int(x), int(y)),
                2,
                (255, 0, 0),
                -1
            )

        # MediaPipe: red
        if mp_points_original is not None:
            for x, y in mp_points_original:
                cv2.circle(
                    visualization,
                    (int(x), int(y)),
                    2,
                    (0, 0, 255),
                    -1
                )

        cv2.imshow("Landmark comparison", visualization)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    finally:
        face_mesh.close()


if __name__ == "__main__":
    main()

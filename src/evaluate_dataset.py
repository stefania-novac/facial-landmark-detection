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
    calculate_nme_per_region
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


def calculate_iou(box_a, box_b):
    """
    Calculate Intersection over Union between two boxes.
    Boxes use the format (x_min, y_min, x_max, y_max).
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

    if union_area == 0:
        return 0.0

    return intersection_area / union_area


def select_dlib_face(faces, bbox):
    """
    Select the detected face with the highest IoU
    with the WFLW bounding box.
    """

    if len(faces) == 0:
        return None

    best_face = None
    best_iou = 0.0

    for face in faces:
        detected_bbox = (
            face.left(),
            face.top(),
            face.right(),
            face.bottom()
        )

        iou = calculate_iou(bbox, detected_bbox)

        if iou > best_iou:
            best_iou = iou
            best_face = face

    return best_face


# Initialize detectors
dlib_detector = dlib.get_frontal_face_detector()
dlib_predictor = dlib.shape_predictor(str(DLIB_MODEL_PATH))

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.5
)


# Test dlib face selection on the first 100 test images

tested = 0
detected = 0

with ANNOTATION_PATH.open("r") as f:
    for line in f:
        values = line.strip().split()

        bbox = np.array(
            values[196:200], dtype=np.float32
        )

        image_path = IMAGES_ROOT / values[-1]
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = dlib_detector(gray, 1)

        selected_face = select_dlib_face(faces, bbox)

        tested += 1

        if selected_face is not None:
            detected += 1

            selected_bbox = (
                selected_face.left(),
                selected_face.top(),
                selected_face.right(),
                selected_face.bottom()
            )

            iou = calculate_iou(bbox, selected_bbox)

            print(
                f"{values[-1]} | "
                f"faces: {len(faces)} | "
                f"IoU: {iou:.3f}"
            )

        if tested == 100:
            break

print(f"\nTested images: {tested}")
print(f"Images with selected face: {detected}")
print(f"Detection rate: {detected / tested * 100:.2f}%")

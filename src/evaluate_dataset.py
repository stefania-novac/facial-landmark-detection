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

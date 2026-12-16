import cv2
import dlib
import mediapipe as mp
import numpy as np
import csv
import time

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

RESULTS_PATH = Path("results/detection_comparison_upsample1_conf01.csv")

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

def select_mediapipe_face_test(results, bbox, image_width, image_height):
    if not results.multi_face_landmarks:
        return None, 0.0

    best_face = None
    best_iou = 0.0

    for face_landmarks in results.multi_face_landmarks:
        points = np.array([
            [point.x * image_width, point.y * image_height]
            for point in face_landmarks.landmark
        ])

        detected_bbox = (
            points[:, 0].min(),
            points[:, 1].min(),
            points[:, 0].max(),
            points[:, 1].max()
        )

        iou = calculate_iou(bbox, detected_bbox)

        if iou > best_iou:
            best_iou = iou
            best_face = face_landmarks

    return best_face, best_iou

# Initialize detectors
dlib_detector = dlib.get_frontal_face_detector()
dlib_predictor = dlib.shape_predictor(str(DLIB_MODEL_PATH))

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=10,
    refine_landmarks=True,
    min_detection_confidence=0.1
)

def save_mediapipe_debug(image, bbox, results, image_name, output_dir):
    debug_image = image.copy()

    # Ground-truth bounding box (WFLW)
    x1, y1, x2, y2 = map(int, bbox)

    cv2.rectangle(
        debug_image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        debug_image,
        "WFLW bbox",
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

    # MediaPipe bounding boxes
    if results.multi_face_landmarks:
        for i, face in enumerate(results.multi_face_landmarks):
            points = np.array([
                [p.x * image.shape[1], p.y * image.shape[0]]
                for p in face.landmark
            ])

            mx1 = int(points[:, 0].min())
            my1 = int(points[:, 1].min())
            mx2 = int(points[:, 0].max())
            my2 = int(points[:, 1].max())

            cv2.rectangle(
                debug_image,
                (mx1, my1),
                (mx2, my2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                debug_image,
                f"MP {i + 1}",
                (mx1, max(my1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

    output_path = output_dir / f"{Path(image_name).stem}.jpg"
    cv2.imwrite(str(output_path), debug_image)

# Test dlib face selection on the first 100 test images

# tested = 0
# detected = 0

# with ANNOTATION_PATH.open("r") as f:
#     for line in f:
#         values = line.strip().split()

#         bbox = np.array(
#             values[196:200], dtype=np.float32
#         )

#         image_path = IMAGES_ROOT / values[-1]
#         image = cv2.imread(str(image_path))

#         if image is None:
#             continue

#         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#         faces = dlib_detector(gray, 1)

#         selected_face = select_dlib_face(faces, bbox)

#         tested += 1

#         if selected_face is not None:
#             detected += 1

#             selected_bbox = (
#                 selected_face.left(),
#                 selected_face.top(),
#                 selected_face.right(),
#                 selected_face.bottom()
#             )

#             iou = calculate_iou(bbox, selected_bbox)

#             print(
#                 f"{values[-1]} | "
#                 f"faces: {len(faces)} | "
#                 f"IoU: {iou:.3f}"
#             )

#         if tested == 100:
#             break

# print(f"\nTested images: {tested}")
# print(f"Images with selected face: {detected}")
# print(f"Detection rate: {detected / tested * 100:.2f}%")


# Test MediaPipe face selection on the first 100 test images

# tested = 0
# detected = 0

# no_face_detected = 0
# association_failed = 0

# debug_dir = Path("results/debug_mediapipe")
# debug_dir.mkdir(parents=True, exist_ok=True)

# debug_saved = 0

# with ANNOTATION_PATH.open("r") as f:
#     for line in f:
#         values = line.strip().split()

#         bbox = np.array(
#             values[196:200], dtype=np.float32
#         )

#         image_path = IMAGES_ROOT / values[-1]
#         image = cv2.imread(str(image_path))

#         if image is None:
#             continue

#         rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#         height, width = image.shape[:2]

#         results = face_mesh.process(rgb_image)

#         selected_face, best_iou = select_mediapipe_face_test(
#             results, bbox, width, height
#         )

#         if not results.multi_face_landmarks:
#             no_face_detected += 1
        
#         elif selected_face is None:
#             association_failed += 1

#         if selected_face is None and debug_saved < 10:
#             save_mediapipe_debug(
#                 image,
#                 bbox,
#                 results,
#                 values[-1],
#                 debug_dir
#             )

#             debug_saved += 1

#         if selected_face is None:
#             print(
#                 f"FAILED: {values[-1]} | "
#                 f"MP faces: {len(results.multi_face_landmarks or [])} | "
#                 f"Best IoU: {best_iou:.3f}"
#             )

#         tested += 1

#         if results.multi_face_landmarks:
#             print(
#                 f"{values[-1]} | "
#                 f"MP faces: {len(results.multi_face_landmarks)} | "
#                 f"Best IoU: {best_iou:.3f}"
#             )
#         else:
#             print(f"{values[-1]} | MP faces: 0")

#         if selected_face is not None:
#             detected += 1

#             points = np.array([
#                 [point.x * width, point.y * height]
#                 for point in selected_face.landmark
#             ])

#             selected_bbox = (
#                 points[:, 0].min(),
#                 points[:, 1].min(),
#                 points[:, 0].max(),
#                 points[:, 1].max()
#             )

#             iou = calculate_iou(bbox, selected_bbox)

#             print(
#                 f"{values[-1]} | "
#                 f"IoU: {iou:.3f}"
#             )

#         if tested == 100:
#             break

# print("\n--- MediaPipe detection analysis ---")
# print(f"Tested images: {tested}")
# print(f"Correctly associated faces: {detected}")
# print(f"No face detected: {no_face_detected}")
# print(f"Face association failed: {association_failed}")

# print(
#     f"Detection rate: "
#     f"{detected / tested * 100:.2f}%"
# )

# print(
#     f"No face rate: "
#     f"{no_face_detected / tested * 100:.2f}%"
# )

# print(
#     f"Association failure rate: "
#     f"{association_failed / tested * 100:.2f}%"
# )

# Evaluate dlib and MediaPipe on the full WFLW test set

tested = 0

dlib_detected = 0
dlib_no_face = 0
dlib_association_failed = 0

mp_detected = 0
mp_no_face = 0
mp_association_failed = 0

dlib_total_time = 0.0
mediapipe_total_time = 0.0

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

try:
    with ANNOTATION_PATH.open("r") as annotation_file, \
         RESULTS_PATH.open("w", newline="", encoding="utf-8") as csv_file:

        fieldnames = [
            "image_name",
            "dlib_num_faces",
            "dlib_status",
            "dlib_iou",
            "dlib_time_seconds",
            "mediapipe_num_faces",
            "mediapipe_status",
            "mediapipe_iou",
            "mediapipe_time_seconds"
        ]

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for line in annotation_file:
            values = line.strip().split()

            bbox = np.array(values[196:200], dtype=np.float32)
            image_name = values[-1]

            image_path = IMAGES_ROOT / image_name
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"WARNING: Could not read {image_name}")
                continue

            height, width = image.shape[:2]

            # --- dlib ---
            start_time = time.perf_counter()

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            dlib_faces = dlib_detector(gray, 1)

            selected_dlib_face = select_dlib_face(dlib_faces, bbox)

            dlib_time = time.perf_counter() - start_time
            dlib_total_time += dlib_time

            dlib_iou = 0.0

            if len(dlib_faces) == 0:
                dlib_no_face += 1
                dlib_status = "no_face"

            elif selected_dlib_face is None:
                dlib_association_failed += 1
                dlib_status = "association_failed"

            else:
                dlib_detected += 1
                dlib_status = "detected"

                selected_bbox = (
                    selected_dlib_face.left(),
                    selected_dlib_face.top(),
                    selected_dlib_face.right(),
                    selected_dlib_face.bottom()
                )

                dlib_iou = calculate_iou(bbox, selected_bbox)

            # --- MediaPipe ---
            start_time = time.perf_counter()

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_results = face_mesh.process(rgb_image)

            mp_faces = mp_results.multi_face_landmarks or []

            selected_mp_face, mp_iou = select_mediapipe_face_test(
                mp_results, bbox, width, height
            )

            mp_time = time.perf_counter() - start_time
            mediapipe_total_time += mp_time

            if len(mp_faces) == 0:
                mp_no_face += 1
                mp_status = "no_face"

            elif selected_mp_face is None:
                mp_association_failed += 1
                mp_status = "association_failed"

            else:
                mp_detected += 1
                mp_status = "detected"

            # --- Save per-image results ---
            writer.writerow({
                "image_name": image_name,
                "dlib_num_faces": len(dlib_faces),
                "dlib_status": dlib_status,
                "dlib_iou": round(dlib_iou, 4),
                "dlib_time_seconds": round(dlib_time, 6),
                "mediapipe_num_faces": len(mp_faces),
                "mediapipe_status": mp_status,
                "mediapipe_iou": round(mp_iou, 4),
                "mediapipe_time_seconds": round(mp_time, 6)
            })

            tested += 1

            if tested % 100 == 0:
                print(f"Processed {tested} / 2500 images...")

finally:
    try:
        face_mesh.close()
    except ValueError as e:
        print(f"MediaPipe cleanup warning: {e}")

# --- Detection summary ---
print("\n--- Detection comparison ---")
print(f"Tested images: {tested}")

print("\nDLIB")
print(f"Correctly associated: {dlib_detected}")
print(f"No face detected: {dlib_no_face}")
print(f"Association failed: {dlib_association_failed}")
print(f"Detection rate: {dlib_detected / tested * 100:.2f}%")

print("\nMEDIAPIPE")
print(f"Correctly associated: {mp_detected}")
print(f"No face detected: {mp_no_face}")
print(f"Association failed: {mp_association_failed}")
print(f"Detection rate: {mp_detected / tested * 100:.2f}%")

# --- Execution time summary ---
print("\n--- Execution time comparison ---")

print(f"dlib total time: {dlib_total_time:.3f} seconds")
print(f"MediaPipe total time: {mediapipe_total_time:.3f} seconds")

print(
    f"dlib average time per image: "
    f"{dlib_total_time / tested * 1000:.3f} ms"
)

print(
    f"MediaPipe average time per image: "
    f"{mediapipe_total_time / tested * 1000:.3f} ms"
)

print(f"\nResults saved to: {RESULTS_PATH}")

# --- Consistency checks ---
assert dlib_detected + dlib_no_face + dlib_association_failed == tested
assert mp_detected + mp_no_face + mp_association_failed == tested
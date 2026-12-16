# Facial Landmark Detection

A project focused on facial landmark detection, landmark localization, and comparative evaluation using pre-trained models.

The project investigates the performance of two facial landmark detection approaches on the WFLW dataset: dlib and MediaPipe.

## Methods

- **dlib** – HOG-based face detection and a pre-trained 68-point facial landmark predictor.
- **MediaPipe** – Face Mesh with 468 facial landmarks, mapped to a 68-point representation for comparison.

## Dataset

**WFLW (Wide Facial Landmarks in-the-Wild)**

- 7,500 training images.
- 2,500 test images.
- 98 annotated facial landmarks per image.
- Includes variations in pose, expression, illumination, makeup, occlusion, and blur.

The experiments use the official WFLW test annotations.

## Methodology

The evaluation is divided into two experiments:

### 1. Face Detection Evaluation

Both methods are evaluated on the original test images.

- dlib HOG detector with `upsample = 1`.
- MediaPipe Face Mesh with `min_detection_confidence = 0.2`.
- Detected faces are associated with the WFLW ground-truth bounding boxes using Intersection over Union (IoU).

Detection rate, detection failures, and execution time are recorded.

### 2. Landmark Localization Evaluation

Landmark localization is evaluated using crops generated from the WFLW ground-truth bounding boxes.

- A padding ratio of `0.2` is used for both methods.
- dlib receives the ground-truth face rectangle.
- MediaPipe performs face detection within the cropped image.
- Both predictions are converted to a common 68-point representation.

This experiment evaluates landmark localization with ground-truth face localization supplied, rather than end-to-end face detection.

## Evaluation Metrics

- **Normalized Mean Error (NME)** – Overall landmark localization error, normalized by the interocular distance.
- **Regional NME** – Error calculated separately for the face contour, eyebrows, nose, eyes, and mouth.
- **Inner-face NME** – Error calculated using the 51 internal landmarks, excluding the face contour.
- **Cumulative Error Distribution (CED)** – Percentage of images whose NME is below a given threshold.
- **Failure Rate (FR)** – Percentage of predictions with NME greater than 10%.
- **Detection Rate** – Percentage of test images for which a face is correctly detected and associated with the ground-truth bounding box.
- **Execution Time** – Runtime measurements for the detection experiments.

Both methods are also compared on the common subset of images where both produce valid predictions.

## Results and Analysis

The experiments include:

- Comparison of face detection performance.
- Evaluation of different MediaPipe detection confidence values and dlib upsampling configurations.
- Padding ratio analysis to investigate the trade-off between detection rate and landmark localization accuracy.
- Overall and region-based landmark localization comparison.
- CED and Failure Rate analysis.
- Qualitative comparison of Ground Truth, dlib, and MediaPipe predictions.

The selected configurations are:

- dlib: `upsample = 1`
- MediaPipe: `min_detection_confidence = 0.2`
- Crop padding ratio: `0.2`

## Project Structure

```text
facial-landmark-detection/
│
├── src/
│   ├── dlib_detector.py
│   ├── mediapipe_detector.py
│   ├── landmark_mapping.py
│   ├── evaluation.py
│   ├── test_mapping.py
│   ├── check_dataset.py
│   ├── evaluate_dataset.py
│   ├── evaluate_crops.py
│   ├── save_failed_crops.py
│   ├── evaluate_padding.py
│   ├── compare_padding_common.py
│   ├── visualize_crop.py
│   ├── plot_results.py
│   └── visualize_qualitative.py
│
├── data/                   # WFLW dataset
├── models/                 # Pre-trained dlib model
├── results/
│   ├── plots/              # Evaluation plots
│   └── qualitative/        # Qualitative comparison images
│
└── README.md
```

## Project Status

**Milestone 3 completed.**

The implementation, experimental evaluation, quantitative analysis, and qualitative visualization have been completed for this milestone.

Further work may include investigating failure cases and exploring additional approaches to facial landmark localization.
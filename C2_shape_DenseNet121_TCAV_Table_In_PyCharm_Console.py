#!/usr/bin/env python3
"""
C2 IRREGULAR-SHAPE CONCEPT -> RADIOLOGIST VALIDATION -> ROC/THRESHOLD -> CAV/TCAV

Pipeline
--------
Binary mask
    ↓
Automatic C2_shape_score
    ↓
Compare with radiologist annotation
    ↓
ROC analysis
    ↓
Optimal threshold tau
    ↓
Automatic concept:
0 = regular
1 = irregular
    ↓
CAV / TCAV analysis (optional)

C2 is the equal-weight average of five standardized, ellipse-aware descriptors:
    F1 = 1 - IoU(lesion mask, moment-matched ellipse)
    F2 = 1 - lesion area / convex-hull area
    F3 = lesion contour perimeter / ellipse perimeter - 1
    F4 = high-frequency Fourier contour energy / total non-DC energy
    F5 = SD(contour curvature) / (mean(abs(curvature)) + epsilon)

The radiologist input file and its existing c1_annotation column are NOT changed,
because these remain the available reference labels (regular=0, irregular=1).
The script is organized so that you normally edit ONLY the USER SETTINGS
section at the top.

CAV/TCAV REPAIR: use all valid masks for geometry concepts, align by complete
BUS-BRA case ID to official classifier folds, select an available held-out fold
with its own checkpoint, use balanced thresholded or continuous-extreme CAVs,
and save audit diagnostics instead of unsafe C2-split fallbacks.
DenseNet-121 requires matching model checkpoints; previous-architecture
checkpoints cannot be used. TRAIN_DENSENET=True for the first DenseNet run.

BUS-BRA IMAGE/MASK NAMING FIX:
Original BUS-BRA image names bus_0001-l.png correspond to mask_0001-l.png.
The prefix is different although the case suffix is identical. A strict
canonicalization of this documented mask prefix is applied to image, mask,
and radiologist case IDs; no numeric-only or order-based matching is used.

Radiologist annotation CSV
--------------------------
Required columns:
    case_id
    c1_annotation

where:
    c1_annotation = 0 -> regular / oval / smooth shape
    c1_annotation = 1 -> irregular shape

Strongly recommended optional columns:
    patient_id
    split

Example:
    case_id,patient_id,c1_annotation,split
    case001,P001,0,train
    case002,P002,1,train
    case003,P003,1,test

The script defaults to AUTO_CREATE_SPLIT=True, so it constructs a new
patient-grouped 80/20 split instead of using an existing split column.

This version automatically creates a grouped 80/20 C2 train/test split.
The C2 annotation split and the official BUS-BRA classifier folds differ.
For strongest cross-pipeline independence, calibrate C2 using only patients
outside the chosen TCAV test fold; see study design notes.

CAV/TCAV
--------
The script now explicitly builds and trains torchvision DenseNet-121
for benign/malignant classification before optional CAV/TCAV.

When enabled:
1. The automatically detected C2 concept is used to form concept-positive
   and concept-negative training examples.
2. Activations are extracted from TARGET_LAYER.
3. A linear logistic-regression CAV is trained.
4. TCAV measures how often the gradient of the selected class score points
   in the CAV direction on evaluation images.

Dependencies
------------
pip install numpy pandas scipy scikit-image scikit-learn matplotlib pillow

For DenseNet-121 and CAV/TCAV:
pip install torch torchvision openpyxl

DenseNet-121: torchvision ImageNet-1K weights available.
Target CAV stage: features.denseblock4 (final convolutional dense block).
Model weights and new concept results are saved under C2_results_DenseNet121.
To compare C1 and C2 fairly, ideally reuse exactly the same DenseNet checkpoint
by setting TRAIN_DENSENET=False and pointing DENSENET_CHECKPOINT to it.
"""

# ======================================================================
# ======================================================================
#                        USER SETTINGS - EDIT HERE
# ======================================================================
# ======================================================================

from pathlib import Path

# ----------------------------------------------------------------------
# 1. DATASET PATHS
# ----------------------------------------------------------------------

ULTRASOUND_DIR = Path(
    r"/Users/simonamoldovanu/Library/Mobile Documents/com~apple~CloudDocs/BUSBRA/Images"
)

BINARY_DIR = Path(
    r"/Users/simonamoldovanu/Library/Mobile Documents/com~apple~CloudDocs/BUSBRA/Masks"
)

# CSV with case_id and existing radiologist SHAPE annotation (legacy c1_annotation column).
ANNOTATION_CSV = Path(
    r"/Users/simonamoldovanu/Library/Mobile Documents/com~apple~CloudDocs/BUSBRA/c1_radiologist_annotations.csv"
)

OUTPUT_DIR = Path(
    r"/Users/simonamoldovanu/Library/Mobile Documents/com~apple~CloudDocs/BUSBRA/C2_results_DenseNet121"
)


# ----------------------------------------------------------------------
# 2. CSV COLUMN NAMES
# ----------------------------------------------------------------------

CASE_ID_COLUMN = "case_id"

# 0 = regular shape
# 1 = irregular shape
RADIOLOGIST_COLUMN = "c1_annotation"

# Optional:
PATIENT_ID_COLUMN = "patient_id"
SPLIT_COLUMN = "split"

TRAIN_SPLIT_NAME = "train"
TEST_SPLIT_NAME = "test"


# ----------------------------------------------------------------------
# 3. MASK SETTINGS
# ----------------------------------------------------------------------

# Example:
# case001_tumor.png -> case001
MASK_SUFFIX = "_tumor"

BINARY_THRESHOLD = 127

CURVATURE_SIGMA = 3.0

MIN_OBJECT_SIZE = 20

CONTOUR_POINTS = 512

# Fourier frequencies |k| >= 5 contribute to the F4 irregularity energy.
FOURIER_MIN_HARMONIC = 5


# ----------------------------------------------------------------------
# 4. THRESHOLD / VALIDATION SETTINGS
# ----------------------------------------------------------------------

# Number of grouped CV folds used to obtain a robust threshold.
# Final tau = median threshold across folds.
N_CV_FOLDS = 5

RANDOM_STATE = 42

# ----------------------------------------------------------------------
# AUTOMATIC PATIENT-LEVEL TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
# The script creates the split itself from the radiologist CSV.
# You DO NOT need a "split" column in c1_radiologist_annotations.csv.
#
# 0.20 = approximately 80% TRAIN / 20% TEST.
TEST_SIZE = 0.20

# Always create a new patient-level split, even if an old "split"
# column is present in the radiologist CSV.
AUTO_CREATE_SPLIT = True


# ----------------------------------------------------------------------
# 5. DENSENET-121 CLASSIFIER + CAV / TCAV
# ----------------------------------------------------------------------
#
# DenseNet-121 uses torchvision.models.densenet121.
# This script constructs torchvision DenseNet-121 with a one-logit head.
#
# BUS-BRA distributes a 5-fold classification CSV containing:
#     ID, Pathology, kFold, ...
#
# Recommended local path:
#     BUSBRA/5-fold-cv.csv
#
# Pathology is mapped as:
#     benign    -> 0
#     malignant -> 1
#
# Split used for DenseNet-121:
#     TEST fold       = 1
#     VALIDATION fold = 2
#     TRAIN folds     = 3, 4, 5
#
# This keeps classifier selection independent from the final TEST fold.

BUSBRA_CLASSIFICATION_CSV = Path(
    r"/Users/simonamoldovanu/Library/Mobile Documents/com~apple~CloudDocs/BUSBRA/5-fold-cv.csv"
)

DENSENET_ID_COLUMN = "ID"
DENSENET_LABEL_COLUMN = "Pathology"
DENSENET_FOLD_COLUMN = "kFold"

DENSENET_TEST_FOLD = 1
DENSENET_VAL_FOLD = 2

# Evaluate ALL FIVE official BUS-BRA patient-held-out folds as test sets.
# Fold 1 uses the original checkpoint; folds 2-5 train separate checkpoints.
# Each fold uses a different validation fold (next fold, cyclically).
RUN_FIVE_FOLD_CLASSIFIER_CV = False  # Set True ONLY if retraining the five models
# Generates an independent per-test-fold confusion matrix and
# overall MCC / ROC-AUC / F1 / accuracy mean +/- sample SD.


# Train DenseNet-121 from ImageNet initialization.
# If False, the script loads DENSENET_CHECKPOINT instead.
TRAIN_DENSENET = False  # Reuse existing densenet121_best.pt; set True only if absent

# Run CAV/TCAV after the new DenseNet-121 classifier has been trained/loaded.
RUN_TCAV = True

# Saved PyTorch checkpoint.
DENSENET_CHECKPOINT = (
    OUTPUT_DIR
    / "densenet121_best.pt"
)

# ImageNet-pretrained initialization.
# Torchvision DenseNet-121 variant; the model outputs a single malignant logit.
DENSENET_MODEL_NAME = "densenet121"
USE_IMAGENET_PRETRAINING = True

# DenseNet-121 training parameters.
MODEL_INPUT_SIZE = 224
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7
LR_SCHEDULER_PATIENCE = 2
LR_SCHEDULER_FACTOR = 0.5

# num_workers=0 is the safest option on macOS / PyCharm.
NUM_WORKERS = 0

# Reproducibility.
TORCH_SEED = 42

# Final dense convolutional block before norm5, pooling and classifier.
# Outputs 1024 x 7 x 7 feature maps for 224 x 224 ultrasound inputs.
TARGET_LAYER = "features.denseblock4"

# Minimum number of automatic C2-positive and C2-negative
# examples needed to train the CAV.
MIN_CAV_EXAMPLES_PER_CLASS = 5

# CAV/TCAV recovery settings (reuses the saved classifier checkpoints).
# "auto" prefers the original held-out fold 1, then tries folds 2-5
# only when a saved checkpoint and held-out concept cases are available.
TCAV_TEST_FOLD = "auto"  # or 1, 2, 3, 4, 5
CAV_EXTREME_FRACTION = 0.25
BALANCE_CAV_CLASSES = True
SKIP_TCAV_IF_INSUFFICIENT = True

# Repeated CAV statistical analysis (same frozen DenseNet checkpoint/test patients).
N_CAV_REPEATS = 40               # Recommended: 30-50 independent resamplings
CAV_REPEAT_SAMPLE_FRACTION = 0.80 # Draw balanced subsets without replacement
N_RANDOM_CONTROLS = 1            # One matched random-label CAV per repetition
CAV_VALIDATION_FRACTION = 0.20    # Reserve training-fold patients for CAV validation
TCAV_PERMUTATIONS = 10000        # Paired sign-flip Monte Carlo test
TCAV_SIGN_EPS = 0.0              # Strictly positive directional derivative, as original
REQUIRE_REPEATED_TCAV_SUCCESS = True  # Fail explicitly instead of silently omitting statistics






# ======================================================================
#                       END USER SETTINGS
# ======================================================================


import json
import warnings
import traceback
import shutil
import re

import numpy as np
import pandas as pd

from PIL import Image

from scipy.ndimage import gaussian_filter1d

import matplotlib.pyplot as plt

from skimage.measure import (
    find_contours,
    label,
    perimeter,
    regionprops,
)

from skimage.morphology import (
    remove_small_holes,
    remove_small_objects,
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
)


# ======================================================================
# CONSTANTS
# ======================================================================

IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}

EPS = 1e-8

RAW_FEATURES = [
    "F1_ellipse_fit_error",
    "F2_solidity_deficit",
    "F3_perimeter_excess",
    "F4_fourier_irregularity",
    "F5_curvature_variability",
]


# ======================================================================
# FILE / CASE MATCHING
# ======================================================================

def normalize_case_id(value) -> str:
    """
    Robustly normalize case IDs so common filename / CSV variations match.

    Examples mapped to the same canonical form:
        case001
        Case001
        case001.png
        case001_tumor.png
        case001_mask.png

    -> case001
    """
    if pd.isna(value):
        return ""

    text = str(value).strip()

    # Keep only basename in case a full path appears in the CSV.
    text = Path(text).name

    # Remove common image extensions.
    lower = text.lower()
    for ext in IMAGE_EXTS:
        if lower.endswith(ext):
            text = text[:-len(ext)]
            lower = text.lower()
            break

    text = text.strip().lower()

    # Remove common segmentation suffixes.
    suffixes = [
        MASK_SUFFIX.lower(),
        "_mask",
        "-mask",
        " mask",
        "_seg",
        "-seg",
        "_segmentation",
        "-segmentation",
    ]

    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if suffix and text.endswith(suffix):
                text = text[:-len(suffix)]
                text = text.strip()
                changed = True

    # Normalize spaces and separators.
    text = re.sub(r"\s+", "", text)
    text = text.replace("-", "_")

    # BUS-BRA ORIGINAL naming convention (verified in published dataset
    # integration code): Images/bus_0001-l.png <-> Masks/mask_0001-l.png.
    # Use ONLY the complete shared case suffix; do not match using the last
    # number or file ordering, which can associate different patient images.
    # This also harmonizes radiologist annotations that use mask filenames.
    # Regex is deliberately narrow to avoid changing unrelated mask IDs.
    match = re.fullmatch(r"mask_(\d+_[lrs])", text)
    if match:
        text = "bus_" + match.group(1)
    match = re.fullmatch(r"mask_(bus_\d+_[lrs])", text)
    if match:
        text = match.group(1)

    return text


def numeric_case_key(value):
    """
    Optional fallback key based on the last integer in the case ID.

    Examples:
        case001 -> 1
        001     -> 1
        patient_case_001 -> 1

    Returns None if no integer is present.
    """
    canonical = normalize_case_id(value)

    numbers = re.findall(r"\d+", canonical)

    if not numbers:
        return None

    return int(numbers[-1])


def get_case_id_from_mask(mask_path: Path) -> str:
    """
    Example:
        case001_tumor.png -> case001
    """
    stem = mask_path.stem

    if MASK_SUFFIX and stem.endswith(MASK_SUFFIX):
        stem = stem[:-len(MASK_SUFFIX)]

    return normalize_case_id(stem)


def find_ultrasound_image(case_id: str):
    """Find original ultrasound image using the same canonical ID convention
    as the official BUS-BRA metadata (including '-' versus '_' differences).
    Avoid numeric-only fallback because a patient may have several images.
    """
    canonical_id = normalize_case_id(case_id)
    candidates = []
    for path in ULTRASOUND_DIR.iterdir():
        if (path.is_file() and path.suffix.lower() in IMAGE_EXTS
                and normalize_case_id(path.stem) == canonical_id):
            candidates.append(path)
    if len(candidates) > 1:
        warnings.warn(f"Ambiguous ultrasound image for {case_id}: "
                      f"{[p.name for p in candidates[:5]]}; skipping")
    return candidates[0] if len(candidates) == 1 else None


# ======================================================================
# LOAD / CLEAN BINARY MASK
# ======================================================================

def load_binary_mask(path: Path) -> np.ndarray:
    """
    Assumes:
        lesion = bright/white
        background = dark/black
    """
    image = Image.open(path).convert("L")
    array = np.asarray(image)

    mask = array > BINARY_THRESHOLD

    mask = remove_small_objects(
        mask,
        min_size=MIN_OBJECT_SIZE,
    )

    mask = remove_small_holes(
        mask,
        area_threshold=MIN_OBJECT_SIZE,
    )

    if mask.sum() == 0:
        raise ValueError("Mask contains no foreground lesion pixels.")

    labelled = label(mask)
    regions = regionprops(labelled)

    if not regions:
        raise ValueError("No connected lesion component found.")

    # Keep largest lesion component.
    largest = max(regions, key=lambda r: r.area)
    mask = labelled == largest.label

    return mask.astype(bool)


# ======================================================================
# CONTOUR UTILITIES
# ======================================================================

def get_largest_contour(mask: np.ndarray) -> np.ndarray:
    contours = find_contours(mask.astype(float), level=0.5)

    if not contours:
        raise ValueError("Could not extract lesion contour.")

    contour = max(contours, key=len)

    if len(contour) < 20:
        raise ValueError("Lesion contour is too short.")

    return contour


def resample_closed_contour(
    contour: np.ndarray,
    n_points: int = CONTOUR_POINTS,
) -> np.ndarray:
    points = np.asarray(contour, dtype=float)

    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])

    delta = np.diff(points, axis=0)
    segment_lengths = np.sqrt(np.sum(delta ** 2, axis=1))

    cumulative = np.concatenate(
        [[0.0], np.cumsum(segment_lengths)]
    )

    total_length = cumulative[-1]

    if total_length <= 0:
        raise ValueError("Degenerate contour.")

    target = np.linspace(
        0.0,
        total_length,
        n_points,
        endpoint=False,
    )

    rows = np.interp(target, cumulative, points[:, 0])
    cols = np.interp(target, cumulative, points[:, 1])

    return np.column_stack([rows, cols])


# ======================================================================
# C2 ELLIPSE-AWARE SHAPE FEATURES (F1-F5)
# ======================================================================

def fit_moment_ellipse(mask: np.ndarray):
    """Fit a translation/rotation/scale-covariant ellipse to the binary area.

    A uniformly filled ellipse has principal covariance eigenvalues a^2/4
    and b^2/4.  The fitted semi-axes are therefore 2*sqrt(eigenvalue).
    The fit is geometric only and requires no radiologist/pathology labels.

    Returns the ellipse inside the image canvas, axes, IoU, and perimeter.
    """
    coords = np.column_stack(np.nonzero(mask)).astype(float)
    if coords.shape[0] < MIN_OBJECT_SIZE:
        raise ValueError("Insufficient foreground pixels for ellipse fitting.")

    center = coords.mean(axis=0)
    centered = coords - center
    cov = centered.T @ centered / len(coords)
    eigenvalues, axes = np.linalg.eigh(cov)
    if not np.all(np.isfinite(eigenvalues)) or eigenvalues.min() <= EPS:
        raise ValueError("Degenerate lesion geometry for ellipse fitting.")
    semi_axes = 2.0 * np.sqrt(eigenvalues)
    minor_radius, major_radius = float(semi_axes[0]), float(semi_axes[1])

    # Ramanujan's second approximation to the perimeter of an ellipse.
    h = ((major_radius - minor_radius) / (major_radius + minor_radius)) ** 2
    ellipse_perimeter = np.pi * (major_radius + minor_radius) * (
        1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h))
    )

    # Restrict rasterization to a crop containing both the lesion and ellipse.
    # Its bounds are derived analytically for a rotated ellipse.
    extent = np.sqrt(np.sum((axes * semi_axes[np.newaxis, :]) ** 2, axis=1))
    shape = mask.shape
    low = np.maximum(0, np.floor(np.minimum(coords.min(axis=0), center - extent) - 2).astype(int))
    high = np.minimum(shape, np.ceil(np.maximum(coords.max(axis=0) + 1, center + extent) + 2).astype(int))
    rr = np.arange(low[0], high[0], dtype=float)[:, None] - center[0]
    cc = np.arange(low[1], high[1], dtype=float)[None, :] - center[1]
    inv = axes @ np.diag(1.0 / (semi_axes ** 2)) @ axes.T
    ellipse = (inv[0, 0] * rr**2 + 2.0 * inv[0, 1] * rr * cc
               + inv[1, 1] * cc**2) <= 1.0
    lesion_crop = mask[low[0]:high[0], low[1]:high[1]]
    intersection = int(np.count_nonzero(lesion_crop & ellipse))
    union = int(np.count_nonzero(lesion_crop | ellipse))
    if union <= 0:
        raise ValueError("Empty union in ellipse-fit calculation.")
    ellipse_iou = float(intersection / union)

    return {
        "ellipse_iou": ellipse_iou,
        "ellipse_perimeter": float(ellipse_perimeter),
        "ellipse_major_axis_length": 2.0 * major_radius,
        "ellipse_minor_axis_length": 2.0 * minor_radius,
    }


def solidity_deficit(mask: np.ndarray):
    """F2 = 1 - A/A_convex_hull."""
    regions = regionprops(label(mask))
    if not regions:
        raise ValueError("No lesion component for solidity.")
    region = max(regions, key=lambda r: r.area)
    solidity = float(region.solidity)
    return 1.0 - solidity, solidity


def fourier_irregularity(contour: np.ndarray) -> float:
    """F4: normalized energy from frequencies |k| >= FOURIER_MIN_HARMONIC.

    Contour is resampled at equally spaced arc-length positions, smoothed
    periodically, and encoded as a translation-invariant complex curve.
    The energy ratio is invariant to scale, rigid rotation, and start point.
    Both positive and negative Fourier frequencies are included to ensure
    orientation-independent irregularity measurements.
    """
    points = resample_closed_contour(contour, n_points=CONTOUR_POINTS)
    x = gaussian_filter1d(points[:, 1], sigma=CURVATURE_SIGMA, mode="wrap")
    y = gaussian_filter1d(points[:, 0], sigma=CURVATURE_SIGMA, mode="wrap")
    z = (x - x.mean()) + 1j * (y - y.mean())
    spectrum = np.fft.fft(z)
    energy = np.abs(spectrum) ** 2
    harmonics = np.abs(np.fft.fftfreq(len(z), d=1.0 / len(z)))
    total = float(energy[harmonics > 0].sum())
    high = float(energy[harmonics >= FOURIER_MIN_HARMONIC].sum())
    if total <= EPS:
        raise ValueError("Degenerate contour for Fourier descriptors.")
    return float(high / (total + EPS))


def curvature_variability(contour: np.ndarray):
    """F5 = SD(kappa) / (mean(abs(kappa)) + epsilon).

    Preserve the original script's contour resampling and smoothing.
    """
    contour = resample_closed_contour(contour, n_points=CONTOUR_POINTS)
    x = contour[:, 1]
    y = contour[:, 0]
    x = gaussian_filter1d(x, sigma=CURVATURE_SIGMA, mode="wrap")
    y = gaussian_filter1d(y, sigma=CURVATURE_SIGMA, mode="wrap")
    dx = (np.roll(x, -1) - np.roll(x, 1)) / 2.0
    dy = (np.roll(y, -1) - np.roll(y, 1)) / 2.0
    ddx = np.roll(x, -1) - 2.0 * x + np.roll(x, 1)
    ddy = np.roll(y, -1) - 2.0 * y + np.roll(y, 1)
    denominator = np.maximum((dx**2 + dy**2)**1.5, EPS)
    curvature = (dx * ddy - dy * ddx) / denominator
    mean_abs = float(np.mean(np.abs(curvature)))
    max_abs = float(np.max(np.abs(curvature)))
    variability = float(np.std(curvature) / (mean_abs + EPS))
    return variability, mean_abs, max_abs


def extract_shape_features(mask: np.ndarray) -> dict:
    """Compute C2 descriptors F1-F5 for a binary lesion mask."""
    contour = get_largest_contour(mask)
    ellipse = fit_moment_ellipse(mask)
    area = float(mask.sum())
    contour_closed = np.vstack([contour, contour[0]]) if not np.allclose(contour[0], contour[-1]) else contour
    contour_perimeter = float(np.linalg.norm(np.diff(contour_closed, axis=0), axis=1).sum())
    if contour_perimeter <= EPS or ellipse["ellipse_perimeter"] <= EPS:
        raise ValueError("Degenerate perimeter in C2 calculation.")
    F1 = 1.0 - ellipse["ellipse_iou"]
    F2, solidity = solidity_deficit(mask)
    F3 = contour_perimeter / ellipse["ellipse_perimeter"] - 1.0
    F4 = fourier_irregularity(contour)
    F5, mean_abs_curvature, max_abs_curvature = curvature_variability(contour)
    return {
        "area": area,
        "perimeter": contour_perimeter,
        "solidity": solidity,
        **ellipse,
        "F1_ellipse_fit_error": F1,
        "F2_solidity_deficit": F2,
        "F3_perimeter_excess": F3,
        "F4_fourier_irregularity": F4,
        "F5_curvature_variability": F5,
        "mean_abs_curvature": mean_abs_curvature,
        "max_abs_curvature": max_abs_curvature,
    }


# ======================================================================
# PROCESS MASK DATASET
# ======================================================================

def process_masks() -> pd.DataFrame:
    mask_files = sorted(
        p
        for p in BINARY_DIR.iterdir()
        if (
            p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
        )
    )

    if not mask_files:
        raise FileNotFoundError(
            f"No supported mask images found in:\n{BINARY_DIR}"
        )

    rows = []
    total = len(mask_files)

    print(f"\nFound {total} binary masks.")

    for index, mask_path in enumerate(
        mask_files,
        start=1,
    ):
        case_id = normalize_case_id(
            get_case_id_from_mask(
                mask_path
            )
        )

        numeric_key = numeric_case_key(
            case_id
        )

        ultrasound_path = find_ultrasound_image(
            case_id
        )

        try:
            mask = load_binary_mask(
                mask_path
            )

            features = extract_shape_features(
                mask
            )

            row = {
                CASE_ID_COLUMN: case_id,
                "_numeric_case_key": numeric_key,
                "binary_mask": mask_path.name,
                "binary_path": str(mask_path.resolve()),
                "ultrasound_image":
                    ultrasound_path.name
                    if ultrasound_path is not None
                    else "",
                "ultrasound_path":
                    str(ultrasound_path.resolve())
                    if ultrasound_path is not None
                    else "",
                **features,
                "status": "ok",
                "error": "",
            }

            print(
                f"[{index}/{total}] "
                f"{mask_path.name} -> OK"
            )

        except Exception as exc:
            row = {
                CASE_ID_COLUMN: case_id,
                "_numeric_case_key": numeric_key,
                "binary_mask": mask_path.name,
                "binary_path": str(mask_path.resolve()),
                "ultrasound_image":
                    ultrasound_path.name
                    if ultrasound_path is not None
                    else "",
                "ultrasound_path":
                    str(ultrasound_path.resolve())
                    if ultrasound_path is not None
                    else "",
                "status": "error",
                "error": str(exc),
            }

            print(
                f"[{index}/{total}] "
                f"{mask_path.name} -> ERROR: {exc}"
            )

        rows.append(row)

    df = pd.DataFrame(rows)

    n_ok = int(
        (df["status"] == "ok").sum()
    )

    if n_ok == 0:
        raise RuntimeError(
            "No masks were processed successfully."
        )

    return df


# ======================================================================
# RADIOLOGIST ANNOTATIONS
# ======================================================================

def load_annotations() -> pd.DataFrame:
    if not ANNOTATION_CSV.exists():
        raise FileNotFoundError(
            f"Radiologist annotation CSV not found:\n"
            f"{ANNOTATION_CSV}"
        )

    ann = pd.read_csv(
        ANNOTATION_CSV
    )

    required = {
        CASE_ID_COLUMN,
        RADIOLOGIST_COLUMN,
    }

    missing = required - set(
        ann.columns
    )

    if missing:
        raise ValueError(
            "Annotation CSV is missing columns: "
            + ", ".join(sorted(missing))
        )

    # Preserve the original physician-provided ID for auditing.
    ann["radiologist_case_id_original"] = ann[
        CASE_ID_COLUMN
    ].astype(str)

    # Canonical ID used for matching.
    ann[CASE_ID_COLUMN] = (
        ann[CASE_ID_COLUMN]
        .map(normalize_case_id)
    )

    ann["_numeric_case_key"] = ann[
        CASE_ID_COLUMN
    ].map(numeric_case_key)

    ann[RADIOLOGIST_COLUMN] = pd.to_numeric(
        ann[RADIOLOGIST_COLUMN],
        errors="coerce",
    )

    ann = ann[
        ann[RADIOLOGIST_COLUMN]
        .isin([0, 1])
    ].copy()

    ann[RADIOLOGIST_COLUMN] = (
        ann[RADIOLOGIST_COLUMN]
        .astype(int)
    )

    if PATIENT_ID_COLUMN not in ann.columns:
        ann[PATIENT_ID_COLUMN] = ann[
            CASE_ID_COLUMN
        ]

    ann[PATIENT_ID_COLUMN] = (
        ann[PATIENT_ID_COLUMN]
        .astype(str)
        .str.strip()
    )

    return ann


# ======================================================================
# AUTOMATIC PATIENT-LEVEL TRAIN / TEST SPLIT
# ======================================================================

def create_patient_level_split(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Automatically create a leakage-safe TRAIN/TEST split.

    Rules
    -----
    1. All images/cases belonging to the same patient stay in ONE split.
    2. The radiologist C2 label is used for stratification.
    3. Approximately TEST_SIZE of cases are placed in TEST.
    4. The split is created only from annotated cases.
    5. Any old 'split' column is overwritten when AUTO_CREATE_SPLIT=True.

    Method
    ------
    StratifiedGroupKFold is used to obtain candidate patient-level splits.
    The fold closest to the desired TEST_SIZE and class distribution is chosen.
    """

    work = df.copy()

    if PATIENT_ID_COLUMN not in work.columns:
        work[PATIENT_ID_COLUMN] = work[
            CASE_ID_COLUMN
        ].astype(str)

    work[PATIENT_ID_COLUMN] = (
        work[PATIENT_ID_COLUMN]
        .astype(str)
        .str.strip()
    )

    y = work[
        RADIOLOGIST_COLUMN
    ].to_numpy(dtype=int)

    groups = work[
        PATIENT_ID_COLUMN
    ].astype(str).to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Automatic splitting requires both radiologist classes: "
            "0 = regular and 1 = irregular."
        )

    n_unique_patients = len(
        np.unique(groups)
    )

    if n_unique_patients < 2:
        raise ValueError(
            "At least two unique patients are required "
            "for a train/test split."
        )

    if not (0.05 <= TEST_SIZE <= 0.50):
        raise ValueError(
            "TEST_SIZE should normally be between 0.05 and 0.50."
        )

    class_counts = np.bincount(
        y,
        minlength=2,
    )

    # For TEST_SIZE=0.20, desired n_splits = 5.
    desired_n_splits = max(
        2,
        int(round(1.0 / TEST_SIZE)),
    )

    n_splits = int(
        min(
            desired_n_splits,
            n_unique_patients,
            class_counts.min(),
        )
    )

    if n_splits < 2:
        raise ValueError(
            "Not enough cases from both radiologist classes "
            "to create a stratified train/test split."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    global_positive_rate = float(
        np.mean(y)
    )

    candidates = []

    for fold_number, (
        train_idx,
        test_idx,
    ) in enumerate(
        splitter.split(
            work,
            y,
            groups=groups,
        ),
        start=1,
    ):
        y_train = y[train_idx]
        y_test = y[test_idx]

        train_groups = set(
            groups[train_idx]
        )

        test_groups = set(
            groups[test_idx]
        )

        overlap = (
            train_groups
            & test_groups
        )

        if overlap:
            continue

        # TRAIN must contain both concept classes because the
        # ROC/Youden threshold is learned from TRAIN.
        if len(np.unique(y_train)) < 2:
            continue

        test_fraction = (
            len(test_idx)
            / len(work)
        )

        test_positive_rate = (
            float(np.mean(y_test))
            if len(y_test) > 0
            else global_positive_rate
        )

        fraction_error = abs(
            test_fraction
            - TEST_SIZE
        )

        class_error = abs(
            test_positive_rate
            - global_positive_rate
        )

        # Prefer a TEST set containing both classes.
        missing_test_class_penalty = (
            0.0
            if len(np.unique(y_test)) == 2
            else 1.0
        )

        score = (
            fraction_error
            + 0.5 * class_error
            + missing_test_class_penalty
        )

        candidates.append(
            {
                "score": score,
                "fold": fold_number,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "test_fraction": test_fraction,
                "test_positive_rate": test_positive_rate,
                "test_has_both_classes":
                    len(np.unique(y_test)) == 2,
            }
        )

    if not candidates:
        raise RuntimeError(
            "Could not create a valid patient-level stratified split."
        )

    best = min(
        candidates,
        key=lambda item: item["score"],
    )

    work[SPLIT_COLUMN] = ""

    work.iloc[
        best["train_idx"],
        work.columns.get_loc(
            SPLIT_COLUMN
        ),
    ] = TRAIN_SPLIT_NAME

    work.iloc[
        best["test_idx"],
        work.columns.get_loc(
            SPLIT_COLUMN
        ),
    ] = TEST_SPLIT_NAME

    train_patients = set(
        work.loc[
            work[SPLIT_COLUMN]
            == TRAIN_SPLIT_NAME,
            PATIENT_ID_COLUMN,
        ].astype(str)
    )

    test_patients = set(
        work.loc[
            work[SPLIT_COLUMN]
            == TEST_SPLIT_NAME,
            PATIENT_ID_COLUMN,
        ].astype(str)
    )

    overlap = (
        train_patients
        & test_patients
    )

    if overlap:
        raise RuntimeError(
            "Internal error: patient leakage detected after automatic split."
        )

    print("\nAUTOMATIC PATIENT-LEVEL SPLIT")
    print("------------------------------------------")
    print(
        f"Selected fold: {best['fold']}"
    )
    print(
        f"TRAIN cases: "
        f"{int((work[SPLIT_COLUMN] == TRAIN_SPLIT_NAME).sum())}"
    )
    print(
        f"TEST cases:  "
        f"{int((work[SPLIT_COLUMN] == TEST_SPLIT_NAME).sum())}"
    )
    print(
        f"TRAIN patients: {len(train_patients)}"
    )
    print(
        f"TEST patients:  {len(test_patients)}"
    )
    print(
        f"Patient overlap: {len(overlap)}"
    )
    print(
        f"Actual TEST fraction: "
        f"{best['test_fraction']:.3f}"
    )
    print(
        f"TEST contains both C2 classes: "
        f"{best['test_has_both_classes']}"
    )
    print("------------------------------------------")

    return work


def get_train_test_masks(
    df: pd.DataFrame,
):
    """
    Read the split generated by create_patient_level_split().
    """

    if SPLIT_COLUMN not in df.columns:
        raise ValueError(
            f"Column '{SPLIT_COLUMN}' is missing. "
            "Run create_patient_level_split() first."
        )

    split = (
        df[SPLIT_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    train_mask = (
        split
        == TRAIN_SPLIT_NAME.lower()
    )

    test_mask = (
        split
        == TEST_SPLIT_NAME.lower()
    )

    if train_mask.sum() == 0:
        raise ValueError(
            "Automatic split produced no TRAIN cases."
        )

    if test_mask.sum() == 0:
        raise ValueError(
            "Automatic split produced no TEST cases."
        )

    return train_mask, test_mask


# ======================================================================
# STANDARDIZATION / C2 SCORE
# ======================================================================

def fit_feature_stats(
    train_df: pd.DataFrame,
) -> dict:
    stats = {}

    for feature in RAW_FEATURES:
        values = pd.to_numeric(
            train_df[feature],
            errors="coerce",
        ).to_numpy(
            dtype=float
        )

        values = values[
            np.isfinite(values)
        ]

        if len(values) == 0:
            raise ValueError(
                f"No valid values for "
                f"{feature}"
            )

        mean_value = float(
            np.mean(values)
        )

        std_value = float(
            np.std(
                values,
                ddof=0,
            )
        )

        if (
            not np.isfinite(std_value)
            or std_value < EPS
        ):
            std_value = 1.0

        stats[feature] = {
            "mean": mean_value,
            "std": std_value,
        }

    return stats


def apply_C2_score(
    df: pd.DataFrame,
    stats: dict,
) -> pd.DataFrame:
    out = df.copy()

    z_columns = []

    for feature in RAW_FEATURES:
        mu = float(
            stats[feature]["mean"]
        )

        sd = float(
            stats[feature]["std"]
        )

        zcol = f"z_{feature}"

        out[zcol] = (
            out[feature]
            - mu
        ) / sd

        z_columns.append(zcol)

    out["C2_shape_score"] = (
        out[z_columns]
        .mean(axis=1)
    )

    return out


# ======================================================================
# ROC / YOUDEN THRESHOLD
# ======================================================================

def youden_threshold(
    y_true,
    scores,
):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    scores = np.asarray(
        scores,
        dtype=float,
    )

    fpr, tpr, thresholds = roc_curve(
        y_true,
        scores,
    )

    J = (
        tpr
        - fpr
    )

    best_index = int(
        np.nanargmax(J)
    )

    return {
        "threshold": float(
            thresholds[best_index]
        ),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "youden_J": float(
            J[best_index]
        ),
    }


def cross_validated_threshold(train_df: pd.DataFrame) -> dict:
    """Group-CV on C2 TRAIN patients only; fit z-scores inside each fit fold.

    For each fold, the threshold is selected on that fold's training patients,
    then evaluated on unseen CV validation patients. The independent C2 TEST
    subset is NEVER used to select a threshold. Each CV fold saves a matrix.
    """
    y = train_df[RADIOLOGIST_COLUMN].to_numpy(dtype=int)
    groups = train_df[PATIENT_ID_COLUMN].astype(str).to_numpy()
    counts = np.bincount(y, minlength=2)
    n_splits = min(N_CV_FOLDS, int(counts.min()), len(np.unique(groups)))
    if n_splits < 2:
        scores = train_df["C2_shape_score"].to_numpy(dtype=float)
        tau = float(youden_threshold(y, scores)["threshold"])
        warnings.warn("Only one C2 threshold fit possible: no CV standard deviation.")
        return {"final_threshold": tau, "fold_thresholds": [tau],
                "method": "single_train_roc", "n_folds": 1}

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=RANDOM_STATE)
    base_folder = OUTPUT_DIR / "C2_5FoldCV"
    base_folder.mkdir(parents=True, exist_ok=True)
    fold_thresholds, fold_rows, oof_rows = [], [], []

    for fold_index, (fit_idx, test_idx) in enumerate(
        splitter.split(train_df, y, groups=groups), start=1
    ):
        fit_df_raw = train_df.iloc[fit_idx].copy()
        heldout_df_raw = train_df.iloc[test_idx].copy()
        if fit_df_raw[RADIOLOGIST_COLUMN].nunique() < 2:
            warnings.warn(f"C2 CV fold {fold_index}: training has one class; skipping fold")
            continue
        # No fold-held-out patients contribute to the normalization parameters.
        fold_stats = fit_feature_stats(fit_df_raw)
        fold_fit = apply_C2_score(fit_df_raw, fold_stats)
        fold_test = apply_C2_score(heldout_df_raw, fold_stats)
        tau = float(youden_threshold(fold_fit[RADIOLOGIST_COLUMN],
                    fold_fit["C2_shape_score"])["threshold"])
        y_true = fold_test[RADIOLOGIST_COLUMN].to_numpy(dtype=int)
        scores = fold_test["C2_shape_score"].to_numpy(dtype=float)
        y_pred = (scores >= tau).astype(int)
        fold_metrics = binary_metrics(y_true, scores, tau)
        fold_metrics["fold"] = fold_index
        fold_metrics["n_patients"] = int(fold_test[PATIENT_ID_COLUMN].nunique())
        fold_rows.append(fold_metrics)
        fold_thresholds.append(tau)
        save_confusion_matrix_figure(
            y_true, y_pred,
            title=f"C2 fold {fold_index}: held-out CV validation (tau={tau:.3f})",
            output_path=base_folder / f"fold_{fold_index:02d}_confusion_matrix.png",
            class_names=("Regular", "Irregular"),
        )
        for (_, row), score, pred in zip(fold_test.iterrows(), scores, y_pred):
            oof_rows.append({"fold": fold_index,
                 "case_id": row[CASE_ID_COLUMN],
                 "patient_id": row[PATIENT_ID_COLUMN],
                 "radiologist_shape": int(row[RADIOLOGIST_COLUMN]),
                 "c2_shape_score": float(score), "tau": tau,
                 "c2_predicted": int(pred)})
        print(f"C2 fold {fold_index}: tau={tau:.6f}, "
              f"accuracy={fold_metrics['accuracy']:.4f}, "
              f"F1={fold_metrics['f1']:.4f}, "
              f"MCC={fold_metrics['mcc']:.4f}, "
              f"AUC={fold_metrics['auc']}")

    if not fold_rows:
        raise RuntimeError("Unable to construct any valid C2 CV folds.")
    pd.DataFrame(fold_rows).to_csv(base_folder / "c2_fold_metrics.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(base_folder / "c2_cv_out_of_fold_predictions.csv", index=False)
    summary = save_cv_metric_summary(fold_rows, base_folder / "c2_mean_sd.csv")
    print("\nC2 5-fold VALIDATION mean +/- sample SD:\n" + summary.to_string(index=False))
    return {"final_threshold": float(np.median(fold_thresholds)),
            "fold_thresholds": fold_thresholds,
            "method": "median_cv_youden", "n_folds": len(fold_rows),
            "cv_summary_csv": str(base_folder / "c2_mean_sd.csv")}


# ======================================================================
# METRICS
# ======================================================================

def binary_metrics(
    y_true,
    scores,
    threshold,
) -> dict:
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    scores = np.asarray(
        scores,
        dtype=float,
    )

    y_pred = (
        scores
        >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    auc = (
        roc_auc_score(
            y_true,
            scores,
        )
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        "n": int(len(y_true)),
        "auc": float(auc)
            if np.isfinite(auc)
            else None,
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "sensitivity": float(sensitivity)
            if np.isfinite(sensitivity)
            else None,
        "specificity": float(specificity)
            if np.isfinite(specificity)
            else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ======================================================================
# ROC PLOTS
# ======================================================================

def save_roc_plot(
    y_true,
    scores,
    threshold,
    title,
    output_path: Path,
):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if len(np.unique(y_true)) < 2:
        print(
            f"Skipping ROC plot '{title}': "
            f"only one class is present."
        )
        return

    fpr, tpr, thresholds = roc_curve(
        y_true,
        scores,
    )

    auc = roc_auc_score(
        y_true,
        scores,
    )

    # Find point closest to selected threshold.
    finite = np.isfinite(
        thresholds
    )

    if finite.any():
        idx_candidates = np.where(
            finite
        )[0]

        idx = idx_candidates[
            np.argmin(
                np.abs(
                    thresholds[finite]
                    - threshold
                )
            )
        ]
    else:
        idx = None

    fig = plt.figure(
        figsize=(6, 6)
    )

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {auc:.3f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
    )

    if idx is not None:
        plt.scatter(
            [fpr[idx]],
            [tpr[idx]],
            s=60,
            label=f"tau = {threshold:.3f}",
        )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        title
    )

    plt.legend(
        loc="lower right"
    )

    plt.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ======================================================================
# FIVE-FOLD METRICS AND CONFUSION MATRICES
# ======================================================================

def save_confusion_matrix_figure(
    y_true,
    y_pred,
    title: str,
    output_path: Path,
    class_names=("Benign", "Malignant"),
):
    """Rows=actual, columns=predicted; display counts and row percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5.4))
    img = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04, label="Cases")
    ax.set_xticks([0, 1], labels=class_names)
    ax.set_yticks([0, 1], labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for row in range(2):
        total = cm[row].sum()
        for col in range(2):
            n = int(cm[row, col])
            percentage = 100.0 * n / total if total else 0.0
            ax.text(col, row, f"{n}\n({percentage:.1f}%)",
                    ha="center", va="center",
                    color="white" if n > cm.max() / 2 and cm.max() else "black",
                    fontsize=12, fontweight="bold")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return cm


def save_cv_metric_summary(rows, out_csv: Path, metrics=("accuracy", "f1", "mcc", "auc")):
    """Mean +/- sample SD across independently held-out folds (not per-image SD)."""
    df = pd.DataFrame(rows)
    report = []
    for name in metrics:
        vals = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        mean = float(np.mean(vals)) if len(vals) else np.nan
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        printable = (f"{mean:.4f} +/- {std:.4f}" if np.isfinite(std)
                     else f"{mean:.4f} +/- NA" if np.isfinite(mean) else "NA")
        report.append({"metric": name, "mean": mean, "std": std,
                       "n_valid_folds": int(len(vals)), "mean_plus_minus_sd": printable})
    result = pd.DataFrame(report)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_csv, index=False)
    return result


# ======================================================================
# DENSENET-121 CLASSIFIER + CAV / TCAV
# ======================================================================

def import_deep_learning_dependencies():
    """Import PyTorch and torchvision DenseNet-121 only for CNN/CAV/TCAV.

    The rule-based C2 geometry and ROC analysis remains available without
    deep-learning dependencies when the CNN and TCAV stages are disabled.
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset, DataLoader
        from torchvision import transforms
        from torchvision.models import densenet121, DenseNet121_Weights
    except (ImportError, RuntimeError) as exc:
        raise ImportError(
            "DenseNet-121 and CAV/TCAV require torch and torchvision.\n"
            "Install into your PyCharm interpreter with:\n"
            "python -m pip install torch torchvision"
        ) from exc

    return {
        "torch": torch,
        "nn": nn,
        "Dataset": Dataset,
        "DataLoader": DataLoader,
        "transforms": transforms,
        "densenet121": densenet121,
        "DenseNet121_Weights": DenseNet121_Weights,
    }


def set_torch_seed(torch):
    np.random.seed(TORCH_SEED)
    torch.manual_seed(TORCH_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TORCH_SEED)


def choose_torch_device(torch):
    """
    Prefer CUDA, then Apple Metal (MPS), otherwise CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


def busbra_patient_id(case_id: str) -> str:
    """
    Derive patient ID from BUS-BRA image ID.

    normalize_case_id() converts "-" to "_", therefore:
        bus_0001-l -> bus_0001_l -> bus_0001
        bus_0001-r -> bus_0001_r -> bus_0001
        bus_0002-s -> bus_0002_s -> bus_0002
    """
    text = normalize_case_id(case_id)

    text = re.sub(
        r"[_-](l|r|s)$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text


def resolve_busbra_ultrasound_image(case_id: str):
    """
    Find a BUS-BRA ultrasound image for an ID from 5-fold-cv.csv.

    IMPORTANT REPAIR:
    Both the CSV ID and each filename stem are normalized before comparison.

    Example:
        CSV ID:           bus_0001-l
        normalized ID:    bus_0001_l

        filename:         bus_0001-l.png
        normalized stem:  bus_0001_l

        -> MATCH

    The previous version normalized only the CSV ID and therefore could
    incorrectly produce zero matches.
    """
    target_raw = str(case_id).strip()
    target_stem = Path(target_raw).stem
    target_lower = target_stem.lower()
    target_normalized = normalize_case_id(target_stem)

    # Fast direct check using the original ID exactly as written.
    for ext in sorted(IMAGE_EXTS):
        candidate = ULTRASOUND_DIR / f"{target_stem}{ext}"
        if candidate.exists():
            return candidate

    # Robust scan: compare both raw lowercase and normalized stems.
    for path in ULTRASOUND_DIR.iterdir():
        if not (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
        ):
            continue

        local_stem = path.stem

        if local_stem.lower() == target_lower:
            return path

        if normalize_case_id(local_stem) == target_normalized:
            return path

    # Conservative numeric fallback:
    # only accept when exactly one local image has that numeric key.
    target_number = numeric_case_key(target_stem)

    if target_number is not None:
        numeric_candidates = []

        for path in ULTRASOUND_DIR.iterdir():
            if not (
                path.is_file()
                and path.suffix.lower() in IMAGE_EXTS
            ):
                continue

            local_number = numeric_case_key(path.stem)

            if local_number == target_number:
                numeric_candidates.append(path)

        if len(numeric_candidates) == 1:
            return numeric_candidates[0]

    return None


def load_densenet121_metadata() -> pd.DataFrame:
    """
    Read BUS-BRA 5-fold-cv.csv.

    Required columns:
        ID
        Pathology
        kFold

    Pathology:
        benign    -> 0
        malignant -> 1
    """
    if not BUSBRA_CLASSIFICATION_CSV.exists():
        raise FileNotFoundError(
            "BUS-BRA classification CSV not found:\n"
            f"{BUSBRA_CLASSIFICATION_CSV}\n\n"
            "Expected the distributed BUS-BRA file '5-fold-cv.csv'."
        )

    df = pd.read_csv(
        BUSBRA_CLASSIFICATION_CSV
    )

    required = {
        DENSENET_ID_COLUMN,
        DENSENET_LABEL_COLUMN,
        DENSENET_FOLD_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "BUS-BRA classification CSV is missing columns: "
            + ", ".join(sorted(missing))
        )

    df = df.copy()

    df["case_id_classifier"] = (
        df[DENSENET_ID_COLUMN]
        .map(normalize_case_id)
    )

    pathology = (
        df[DENSENET_LABEL_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    label_map = {
        "benign": 0,
        "malignant": 1,
    }

    df["diagnosis_label"] = pathology.map(
        label_map
    )

    df[DENSENET_FOLD_COLUMN] = pd.to_numeric(
        df[DENSENET_FOLD_COLUMN],
        errors="coerce",
    )

    df = df[
        df["diagnosis_label"].isin([0, 1])
        & df[DENSENET_FOLD_COLUMN].notna()
    ].copy()

    df[DENSENET_FOLD_COLUMN] = (
        df[DENSENET_FOLD_COLUMN]
        .astype(int)
    )

    df["patient_id_classifier"] = (
        df["case_id_classifier"]
        .map(busbra_patient_id)
    )

    image_paths = []

    for case_id in df["case_id_classifier"]:
        image_path = resolve_busbra_ultrasound_image(
            case_id
        )

        image_paths.append(
            str(image_path.resolve())
            if image_path is not None
            else ""
        )

    df["ultrasound_path_classifier"] = (
        image_paths
    )

    missing_images = (
        df["ultrasound_path_classifier"]
        .astype(str)
        .str.len()
        == 0
    )

    if missing_images.any():
        missing_table = df.loc[
            missing_images,
            [
                "case_id_classifier",
                DENSENET_LABEL_COLUMN,
                DENSENET_FOLD_COLUMN,
            ],
        ].copy()

        missing_table.to_csv(
            OUTPUT_DIR
            / "densenet121_missing_images.csv",
            index=False,
        )

        print(
            f"\nWARNING: {int(missing_images.sum())} "
            "classification rows have no matching ultrasound image."
        )

        df = df.loc[
            ~missing_images
        ].copy()

    if len(df) == 0:
        local_examples = [
            p.stem
            for p in sorted(ULTRASOUND_DIR.iterdir())
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
        ][:10]

        csv_examples = (
            pd.read_csv(BUSBRA_CLASSIFICATION_CSV)[DENSENET_ID_COLUMN]
            .astype(str)
            .head(10)
            .tolist()
        )

        raise RuntimeError(
            "No BUS-BRA classification images could be matched.\n\n"
            "The script now normalizes BOTH the 5-fold CSV IDs and local "
            "filename stems, including '-' versus '_' differences.\n\n"
            f"First CSV IDs: {csv_examples}\n"
            f"First local image stems: {local_examples}\n\n"
            "If your ultrasound files were renamed to unrelated names "
            "(for example case001.png, case002.png, ...), an explicit "
            "mapping to the original BUS-BRA IDs is required; pathology "
            "labels must not be assigned by guessing."
        )

    # ----------------------------------------------------------
    # Patient-level leakage verification of BUS-BRA folds
    # ----------------------------------------------------------

    patient_fold_counts = (
        df.groupby(
            "patient_id_classifier"
        )[DENSENET_FOLD_COLUMN]
        .nunique()
    )

    bad_patients = patient_fold_counts[
        patient_fold_counts > 1
    ]

    if len(bad_patients) > 0:
        raise RuntimeError(
            "The classifier fold CSV places the same derived patient "
            "in multiple folds. Example patient IDs: "
            f"{bad_patients.index.tolist()[:10]}"
        )

    return df


def split_densenet121_metadata(
    df: pd.DataFrame,
):
    """
    Use one BUS-BRA fold for TEST, one for VALIDATION,
    and the remaining folds for TRAIN.
    """
    test_df = df[
        df[DENSENET_FOLD_COLUMN]
        == DENSENET_TEST_FOLD
    ].copy()

    val_df = df[
        df[DENSENET_FOLD_COLUMN]
        == DENSENET_VAL_FOLD
    ].copy()

    train_df = df[
        ~df[DENSENET_FOLD_COLUMN]
        .isin(
            [
                DENSENET_TEST_FOLD,
                DENSENET_VAL_FOLD,
            ]
        )
    ].copy()

    if len(train_df) == 0:
        raise RuntimeError(
            "DenseNet TRAIN split is empty."
        )

    if len(val_df) == 0:
        raise RuntimeError(
            "DenseNet VALIDATION split is empty."
        )

    if len(test_df) == 0:
        raise RuntimeError(
            "DenseNet TEST split is empty."
        )

    # Require both pathology classes for meaningful AUC.
    for name, subset in [
        ("TRAIN", train_df),
        ("VALIDATION", val_df),
        ("TEST", test_df),
    ]:
        if subset["diagnosis_label"].nunique() < 2:
            raise RuntimeError(
                f"DenseNet {name} split contains only one pathology class."
            )

    train_patients = set(
        train_df[
            "patient_id_classifier"
        ]
    )

    val_patients = set(
        val_df[
            "patient_id_classifier"
        ]
    )

    test_patients = set(
        test_df[
            "patient_id_classifier"
        ]
    )

    if train_patients & val_patients:
        raise RuntimeError(
            "Patient leakage between DenseNet TRAIN and VALIDATION."
        )

    if train_patients & test_patients:
        raise RuntimeError(
            "Patient leakage between DenseNet TRAIN and TEST."
        )

    if val_patients & test_patients:
        raise RuntimeError(
            "Patient leakage between DenseNet VALIDATION and TEST."
        )

    summary = pd.DataFrame(
        {
            "subset": [
                "train",
                "validation",
                "test",
            ],
            "n_images": [
                len(train_df),
                len(val_df),
                len(test_df),
            ],
            "n_patients": [
                train_df[
                    "patient_id_classifier"
                ].nunique(),
                val_df[
                    "patient_id_classifier"
                ].nunique(),
                test_df[
                    "patient_id_classifier"
                ].nunique(),
            ],
            "benign_0": [
                int(
                    (
                        train_df[
                            "diagnosis_label"
                        ] == 0
                    ).sum()
                ),
                int(
                    (
                        val_df[
                            "diagnosis_label"
                        ] == 0
                    ).sum()
                ),
                int(
                    (
                        test_df[
                            "diagnosis_label"
                        ] == 0
                    ).sum()
                ),
            ],
            "malignant_1": [
                int(
                    (
                        train_df[
                            "diagnosis_label"
                        ] == 1
                    ).sum()
                ),
                int(
                    (
                        val_df[
                            "diagnosis_label"
                        ] == 1
                    ).sum()
                ),
                int(
                    (
                        test_df[
                            "diagnosis_label"
                        ] == 1
                    ).sum()
                ),
            ],
        }
    )

    summary.to_csv(
        OUTPUT_DIR
        / "densenet121_split_summary.csv",
        index=False,
    )

    return (
        train_df,
        val_df,
        test_df,
        summary,
    )


def build_densenet121_transforms(transforms):
    """
    DenseNet-121 / ImageNet normalization.

    TRAIN receives mild augmentation.
    VALIDATION and TEST are deterministic.
    """
    imagenet_mean = [
        0.485,
        0.456,
        0.406,
    ]

    imagenet_std = [
        0.229,
        0.224,
        0.225,
    ]

    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(
                MODEL_INPUT_SIZE,
                scale=(0.90, 1.00),
                ratio=(0.95, 1.05),
            ),
            transforms.RandomHorizontalFlip(
                p=0.5
            ),
            transforms.RandomRotation(
                degrees=10
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=imagenet_mean,
                std=imagenet_std,
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(
                MODEL_INPUT_SIZE
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=imagenet_mean,
                std=imagenet_std,
            ),
        ]
    )

    return (
        train_transform,
        eval_transform,
    )


def create_ultrasound_dataset_class(
    Dataset,
):
    class UltrasoundClassificationDataset(
        Dataset
    ):
        def __init__(
            self,
            dataframe,
            transform,
        ):
            self.df = (
                dataframe
                .reset_index(drop=True)
                .copy()
            )

            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(
            self,
            index,
        ):
            row = self.df.iloc[
                index
            ]

            image = Image.open(
                row[
                    "ultrasound_path_classifier"
                ]
            ).convert("RGB")

            image = self.transform(
                image
            )

            label_value = float(
                row[
                    "diagnosis_label"
                ]
            )

            return (
                image,
                label_value,
                row[
                    "case_id_classifier"
                ],
            )

    return UltrasoundClassificationDataset


def build_densenet121(deps, pretrained=True):
    """Construct torchvision DenseNet-121 with a single malignant logit.

    ImageNet-1K initialization is optional. The original 1000-class head is
    replaced by a one-output linear layer for binary BCE-with-logits training.
    The CAV target `features.denseblock4` outputs spatial feature maps
    [B, 1024, 7, 7] for 224x224 inputs; it lies upstream of the final
    normalization and classification head, allowing gradient-based TCAV.
    """
    weights = (
        deps["DenseNet121_Weights"].DEFAULT if pretrained else None
    )
    try:
        model = deps["densenet121"](weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not construct DenseNet-121. If pretrained=True, ensure "
            "your connection permits downloading torchvision ImageNet weights; "
            f"underlying error: {exc}"
        ) from exc

    in_features = int(model.classifier.in_features)
    model.classifier = deps["nn"].Linear(in_features, 1)
    if model.classifier.out_features != 1:
        raise RuntimeError("DenseNet-121 must have a one-logit output head")
    if TARGET_LAYER not in dict(model.named_modules()):
        raise RuntimeError(
            f"CAV target layer '{TARGET_LAYER}' is not present in DenseNet-121. "
            "The expected torchvision layer is 'features.denseblock4'."
        )
    return model


def evaluate_densenet121(
    model,
    loader,
    criterion,
    device,
    torch,
):
    model.eval()

    losses = []
    labels_all = []
    probabilities_all = []
    ids_all = []

    with torch.no_grad():
        for (
            images,
            labels,
            case_ids,
        ) in loader:

            images = images.to(
                device
            )

            labels = (
                labels
                .float()
                .to(device)
            )

            logits = (
                model(images)
                .view(-1)
            )

            loss = criterion(
                logits,
                labels,
            )

            probs = torch.sigmoid(
                logits
            )

            losses.append(
                float(
                    loss.detach()
                    .cpu()
                    .item()
                )
            )

            labels_all.extend(
                labels.detach()
                .cpu()
                .numpy()
                .astype(int)
                .tolist()
            )

            probabilities_all.extend(
                probs.detach()
                .cpu()
                .numpy()
                .astype(float)
                .tolist()
            )

            ids_all.extend(
                list(case_ids)
            )

    y_true = np.asarray(
        labels_all,
        dtype=int,
    )

    probs = np.asarray(
        probabilities_all,
        dtype=float,
    )

    auc = (
        float(
            roc_auc_score(
                y_true,
                probs,
            )
        )
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    mean_loss = (
        float(
            np.mean(losses)
        )
        if losses
        else np.nan
    )

    return {
        "loss": mean_loss,
        "auc": auc,
        "y_true": y_true,
        "probabilities": probs,
        "case_ids": ids_all,
    }


def train_densenet121_classifier():
    """
    Train ImageNet-pretrained DenseNet-121 for:
        benign (0) vs malignant (1).

    Model selection:
        highest VALIDATION ROC-AUC.

    TEST is not used for optimization, early stopping,
    learning-rate scheduling, or threshold selection.
    """
    deps = import_deep_learning_dependencies()

    torch = deps["torch"]
    DataLoader = deps["DataLoader"]
    transforms = deps["transforms"]

    set_torch_seed(
        torch
    )

    device = choose_torch_device(
        torch
    )

    print(
        f"\nDenseNet device: {device}"
    )

    metadata = load_densenet121_metadata()

    (
        train_df,
        val_df,
        test_df,
        split_summary,
    ) = split_densenet121_metadata(
        metadata
    )

    metadata.to_csv(
        OUTPUT_DIR
        / "densenet121_metadata_resolved.csv",
        index=False,
    )

    print(
        "\nDenseNet split summary:"
    )

    print(
        split_summary.to_string(
            index=False
        )
    )

    (
        train_transform,
        eval_transform,
    ) = build_densenet121_transforms(
        transforms
    )

    UltrasoundDataset = (
        create_ultrasound_dataset_class(
            deps["Dataset"]
        )
    )

    train_dataset = UltrasoundDataset(
        train_df,
        train_transform,
    )

    val_dataset = UltrasoundDataset(
        val_df,
        eval_transform,
    )

    test_dataset = UltrasoundDataset(
        test_df,
        eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    model = build_densenet121(
        deps,
        pretrained=USE_IMAGENET_PRETRAINING,
    ).to(device)

    n_benign = int(
        (
            train_df[
                "diagnosis_label"
            ] == 0
        ).sum()
    )

    n_malignant = int(
        (
            train_df[
                "diagnosis_label"
            ] == 1
        ).sum()
    )

    if (
        n_benign == 0
        or n_malignant == 0
    ):
        raise RuntimeError(
            "DenseNet TRAIN must contain both benign and malignant cases."
        )

    # Positive class = malignant.
    positive_weight = (
        n_benign
        / n_malignant
    )

    pos_weight_tensor = torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=device,
    )

    criterion = (
        deps["nn"]
        .BCEWithLogitsLoss(
            pos_weight=pos_weight_tensor
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE,
        )
    )

    best_val_auc = -np.inf
    epochs_without_improvement = 0
    history_rows = []

    DENSENET_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        model.train()

        train_losses = []
        train_labels = []
        train_probs = []

        for (
            images,
            labels,
            case_ids,
        ) in train_loader:

            images = images.to(
                device
            )

            labels = (
                labels
                .float()
                .to(device)
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = (
                model(images)
                .view(-1)
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            optimizer.step()

            probs = torch.sigmoid(
                logits
            )

            train_losses.append(
                float(
                    loss.detach()
                    .cpu()
                    .item()
                )
            )

            train_labels.extend(
                labels.detach()
                .cpu()
                .numpy()
                .astype(int)
                .tolist()
            )

            train_probs.extend(
                probs.detach()
                .cpu()
                .numpy()
                .astype(float)
                .tolist()
            )

        train_auc = float(
            roc_auc_score(
                train_labels,
                train_probs,
            )
        )

        train_loss = float(
            np.mean(
                train_losses
            )
        )

        val_result = evaluate_densenet121(
            model,
            val_loader,
            criterion,
            device,
            torch,
        )

        val_auc = float(
            val_result[
                "auc"
            ]
        )

        scheduler.step(
            val_auc
        )

        current_lr = float(
            optimizer.param_groups[0][
                "lr"
            ]
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_auc": train_auc,
                "val_loss":
                    val_result["loss"],
                "val_auc":
                    val_auc,
                "learning_rate":
                    current_lr,
            }
        )

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train loss={train_loss:.4f} | "
            f"train AUC={train_auc:.4f} | "
            f"val loss={val_result['loss']:.4f} | "
            f"val AUC={val_auc:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if val_auc > (
            best_val_auc
            + 1e-6
        ):
            best_val_auc = val_auc

            epochs_without_improvement = 0

            checkpoint = {
                "architecture":
                    "DenseNet-121",
                "torchvision_model_name": DENSENET_MODEL_NAME,
                "model_state_dict":
                    model.state_dict(),
                "best_val_auc":
                    float(best_val_auc),
                "input_size":
                    int(
                        MODEL_INPUT_SIZE
                    ),
                "imagenet_pretrained":
                    bool(
                        USE_IMAGENET_PRETRAINING
                    ),
                "test_fold":
                    int(
                        DENSENET_TEST_FOLD
                    ),
                "validation_fold":
                    int(
                        DENSENET_VAL_FOLD
                    ),
                "label_mapping": {
                    "benign": 0,
                    "malignant": 1,
                },
                "positive_class":
                    "malignant",
                "positive_weight":
                    float(
                        positive_weight
                    ),
            }

            torch.save(
                checkpoint,
                DENSENET_CHECKPOINT,
            )

        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                "\nEarly stopping: "
                f"validation AUC did not improve for "
                f"{EARLY_STOPPING_PATIENCE} epochs."
            )
            break

    history_df = pd.DataFrame(
        history_rows
    )

    history_df.to_csv(
        OUTPUT_DIR
        / "densenet121_training_history.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # Reload best VALIDATION checkpoint
    # ----------------------------------------------------------

    model = load_densenet121_checkpoint(
        deps=deps,
        device=device,
    )

    # Use VALIDATION only to choose binary decision threshold.
    val_result = evaluate_densenet121(
        model,
        val_loader,
        criterion,
        device,
        torch,
    )

    val_threshold_info = youden_threshold(
        val_result[
            "y_true"
        ],
        val_result[
            "probabilities"
        ],
    )

    diagnosis_tau = float(
        val_threshold_info[
            "threshold"
        ]
    )

    # TEST remains independent.
    test_result = evaluate_densenet121(
        model,
        test_loader,
        criterion,
        device,
        torch,
    )

    val_metrics = binary_metrics(
        val_result[
            "y_true"
        ],
        val_result[
            "probabilities"
        ],
        diagnosis_tau,
    )

    test_metrics = binary_metrics(
        test_result[
            "y_true"
        ],
        test_result[
            "probabilities"
        ],
        diagnosis_tau,
    )

    save_roc_plot(
        val_result[
            "y_true"
        ],
        val_result[
            "probabilities"
        ],
        diagnosis_tau,
        title=(
            "DenseNet-121 - "
            "VALIDATION ROC"
        ),
        output_path=(
            OUTPUT_DIR
            / "densenet121_ROC_validation.png"
        ),
    )

    save_roc_plot(
        test_result[
            "y_true"
        ],
        test_result[
            "probabilities"
        ],
        diagnosis_tau,
        title=(
            "DenseNet-121 - "
            "TEST ROC"
        ),
        output_path=(
            OUTPUT_DIR
            / "densenet121_ROC_test.png"
        ),
    )

    prediction_table = pd.DataFrame(
        {
            "case_id":
                test_result[
                    "case_ids"
                ],
            "diagnosis_true":
                test_result[
                    "y_true"
                ],
            "malignant_probability":
                test_result[
                    "probabilities"
                ],
            "diagnosis_predicted":
                (
                    test_result[
                        "probabilities"
                    ]
                    >= diagnosis_tau
                ).astype(int),
        }
    )

    prediction_table.to_csv(
        OUTPUT_DIR
        / "densenet121_test_predictions.csv",
        index=False,
    )

    save_confusion_matrix_figure(
        test_result["y_true"],
        (test_result["probabilities"] >= diagnosis_tau).astype(int),
        title=f"DenseNet-121 fold {DENSENET_TEST_FOLD}: held-out TEST",
        output_path=OUTPUT_DIR / "densenet121_confusion_matrix_test.png",
        class_names=("Benign", "Malignant"),
    )

    classifier_summary = {
        "architecture":
            "DenseNet-121",
        "torchvision_model_name": DENSENET_MODEL_NAME,
        "initialization":
            (
                "ImageNet pretrained"
                if USE_IMAGENET_PRETRAINING
                else "random"
            ),
        "input_size":
            int(
                MODEL_INPUT_SIZE
            ),
        "optimizer":
            "AdamW",
        "learning_rate":
            float(
                LEARNING_RATE
            ),
        "weight_decay":
            float(
                WEIGHT_DECAY
            ),
        "batch_size":
            int(
                BATCH_SIZE
            ),
        "max_epochs":
            int(
                MAX_EPOCHS
            ),
        "early_stopping_patience":
            int(
                EARLY_STOPPING_PATIENCE
            ),
        "positive_class":
            "malignant",
        "positive_weight":
            float(
                positive_weight
            ),
        "validation_threshold":
            float(
                diagnosis_tau
            ),
        "best_validation_auc":
            float(
                best_val_auc
            ),
        "validation_metrics":
            val_metrics,
        "test_metrics":
            test_metrics,
        "checkpoint":
            str(
                DENSENET_CHECKPOINT
            ),
    }

    with open(
        OUTPUT_DIR
        / "densenet121_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            classifier_summary,
            file,
            indent=2,
        )

    return (
        classifier_summary,
        metadata,
    )


def load_densenet121_checkpoint(
    deps=None,
    device=None,
    checkpoint_path=None,
):
    """
    Reconstruct DenseNet-121 explicitly and load the saved state dict.
    No generic TorchScript model is used.
    """
    if deps is None:
        deps = import_deep_learning_dependencies()

    torch = deps["torch"]

    if device is None:
        device = choose_torch_device(
            torch
        )

    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else DENSENET_CHECKPOINT
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "DenseNet-121 checkpoint not found:\n"
            f"{checkpoint_path}\n\n"
            "Set TRAIN_DENSENET=True first, or provide an existing "
            "checkpoint created by this script."
        )

    model = build_densenet121(
        deps,
        pretrained=False,
    )

    # PyTorch versions differ in torch.load keyword support.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

    ckpt_arch = str(checkpoint.get("architecture", "")).lower()
    if "densenet" not in ckpt_arch:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path}' is not a DenseNet-121 checkpoint "
            f"(architecture={checkpoint.get('architecture')!r}). "
            "Train DenseNet-121 first; previous-architecture checkpoints are incompatible."
        )
    ckpt_name = checkpoint.get("torchvision_model_name")
    if ckpt_name is not None and ckpt_name != DENSENET_MODEL_NAME:
        raise RuntimeError(
            f"Checkpoint model variant {ckpt_name!r} differs from "
            f"current DENSENET_MODEL_NAME={DENSENET_MODEL_NAME!r}."
        )
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(
        device
    )

    model.eval()

    return model


def load_or_prepare_densenet121():
    """
    Train DenseNet-121 if requested; otherwise load the checkpoint.
    """
    if TRAIN_DENSENET:
        return train_densenet121_classifier()

    metadata = load_densenet121_metadata()

    deps = import_deep_learning_dependencies()

    device = choose_torch_device(
        deps["torch"]
    )

    _ = load_densenet121_checkpoint(
        deps=deps,
        device=device,
    )

    return (
        {
            "architecture":
                "DenseNet-121",
            "checkpoint":
                str(
                    DENSENET_CHECKPOINT
                ),
            "training_skipped":
                True,
        },
        metadata,
    )


def run_fivefold_densenet121_cv(primary_summary: dict):
    """Evaluate each official BUS-BRA fold once as held-out TEST.

    Fold 1 reuses the main run (test=1, validation=2). For held-out folds
    2..5, one distinct fold serves as validation and the other three as
    training. Every fold fits an independent custom DenseNet-121 from random weights.

    Save five fold-specific TEST confusion matrices plus mean +/- sample SD.
    One trained model (fold 1) remains at the original checkpoint location,
    and is used later for the original CAV/TCAV analysis.
    """
    global OUTPUT_DIR, DENSENET_CHECKPOINT, DENSENET_TEST_FOLD, DENSENET_VAL_FOLD
    if not TRAIN_DENSENET:
        warnings.warn("Five-fold model CV requires TRAIN_DENSENET=True; skipping.")
        return None
    if DENSENET_TEST_FOLD != 1 or DENSENET_VAL_FOLD != 2:
        raise ValueError("Five-fold CV currently expects main TEST fold=1, VAL fold=2")

    original_output = OUTPUT_DIR
    original_ckpt = DENSENET_CHECKPOINT
    original_test = DENSENET_TEST_FOLD
    original_val = DENSENET_VAL_FOLD
    cv_root = original_output / "DenseNet121_5FoldCV"
    cv_root.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    try:
        for test_fold in range(1, 6):
            val_fold = (test_fold % 5) + 1
            fold_dir = cv_root / f"fold_{test_fold:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            if test_fold == 1:
                summary = primary_summary
                # Preserve primary run's output and checkpoint, without retraining.
                for source_name, target_name in [
                    ("densenet121_metrics.json", "densenet121_metrics.json"),
                    ("densenet121_test_predictions.csv", "densenet121_test_predictions.csv"),
                    ("densenet121_ROC_test.png", "densenet121_ROC_test.png"),
                    ("densenet121_training_history.csv", "densenet121_training_history.csv"),
                    ("densenet121_split_summary.csv", "densenet121_split_summary.csv")
                ]:
                    src = original_output / source_name
                    if src.exists():
                        shutil.copy2(src, fold_dir / target_name)
            else:
                # Isolate each fold's checkpoint and reports from the primary
                # run. Restore ALL globals in finally so TCAV uses fold 1.
                OUTPUT_DIR = fold_dir
                DENSENET_CHECKPOINT = fold_dir / "densenet121_best.pt"
                DENSENET_TEST_FOLD = test_fold
                DENSENET_VAL_FOLD = val_fold
                print(f"\n=== DENSENET FOLD {test_fold}/5: "
                      f"TEST={test_fold}, VAL={val_fold}, "
                      f"TRAIN={sorted(set(range(1, 6)) - {test_fold, val_fold})} ===")
                summary, _ = train_densenet121_classifier()

            metrics = summary.get("test_metrics", {})
            predictions_path = fold_dir / "densenet121_test_predictions.csv"
            if not predictions_path.exists():
                raise RuntimeError(f"Missing fold {test_fold} test predictions: "
                                   f"{predictions_path}")
            predictions = pd.read_csv(predictions_path)
            y_true = predictions["diagnosis_true"].to_numpy(dtype=int)
            y_pred = predictions["diagnosis_predicted"].to_numpy(dtype=int)
            cm = save_confusion_matrix_figure(
                y_true, y_pred,
                title=f"DenseNet-121 fold {test_fold}: HELD-OUT TEST",
                output_path=fold_dir / "confusion_matrix_test.png",
                class_names=("Benign", "Malignant"),
            )
            pd.DataFrame(cm, columns=["pred_benign", "pred_malignant"],
                index=["true_benign", "true_malignant"]).to_csv(
                    fold_dir / "confusion_matrix_test_counts.csv")
            row = {"test_fold": test_fold, "validation_fold": val_fold,
                   "training_folds": ",".join(map(str,
                       sorted(set(range(1, 6)) - {test_fold, val_fold}))),
                   "n_test_images": int(len(predictions)),
                   "accuracy": metrics.get("accuracy"),
                   "f1": metrics.get("f1"),
                   "mcc": metrics.get("mcc"),
                   "auc": metrics.get("auc"),
                   "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                   "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
                   "diagnostic_threshold_from_val": summary.get("validation_threshold")}
            fold_rows.append(row)
            print(f"FOLD {test_fold} TEST: "
                  f"Accuracy={row['accuracy']:.4f}, "
                  f"F1={row['f1']:.4f}, MCC={row['mcc']:.4f}, "
                  f"AUC={row['auc']:.4f}")
            pd.DataFrame(fold_rows).to_csv(
                cv_root / "densenet121_5fold_test_metrics.csv", index=False)
    finally:
        OUTPUT_DIR = original_output
        DENSENET_CHECKPOINT = original_ckpt
        DENSENET_TEST_FOLD = original_test
        DENSENET_VAL_FOLD = original_val

    result = save_cv_metric_summary(
        fold_rows, cv_root / "densenet121_5fold_mean_sd.csv")
    print("\nDENSENET FIVE-FOLD TEST mean +/- sample SD:\n" +
          result.to_string(index=False))
    print(f"\nAll five confusion matrices saved to: {cv_root}")
    return {"fold_metrics_csv": str(cv_root / "densenet121_5fold_test_metrics.csv"),
            "mean_sd_csv": str(cv_root / "densenet121_5fold_mean_sd.csv"),
            "n_folds": len(fold_rows)}


def get_module_by_name(
    model,
    layer_name: str,
):
    module = model

    for part in layer_name.split("."):
        if part.isdigit():
            module = module[
                int(part)
            ]
        else:
            module = getattr(
                module,
                part,
            )

    return module


def build_tcav_transform(
    transforms,
):
    """
    Deterministic preprocessing for CAV/TCAV.
    """
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(
                MODEL_INPUT_SIZE
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )


def load_ultrasound_tensor(
    image_path: Path,
    transform,
):
    image = Image.open(
        image_path
    ).convert("RGB")

    return transform(
        image
    )


def pooled_vector_from_tensor(
    tensor,
):
    """
    Convert [B,C,H,W] activations/gradients to [B,C]
    by global average pooling.
    """
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)

    if tensor.ndim == 2:
        return tensor

    spatial_dims = tuple(
        range(
            2,
            tensor.ndim,
        )
    )

    return tensor.mean(
        dim=spatial_dims
    )


def extract_activation_matrix(
    model,
    layer,
    image_paths,
    transform,
    torch,
    device,
):
    activation_holder = {}

    def hook_fn(
        module,
        inputs,
        output,
    ):
        activation_holder[
            "activation"
        ] = output

    handle = layer.register_forward_hook(
        hook_fn
    )

    vectors = []
    valid_paths = []

    try:
        with torch.no_grad():
            for image_path in image_paths:
                try:
                    tensor = (
                        load_ultrasound_tensor(
                            Path(
                                image_path
                            ),
                            transform,
                        )
                        .unsqueeze(0)
                        .to(device)
                    )

                    activation_holder.clear()

                    _ = model(
                        tensor
                    )

                    activation = (
                        activation_holder.get(
                            "activation"
                        )
                    )

                    if activation is None:
                        raise RuntimeError(
                            "Target-layer hook did not capture activations."
                        )

                    vector = pooled_vector_from_tensor(
                        activation
                    )[0]

                    vectors.append(
                        vector.detach()
                        .cpu()
                        .numpy()
                    )

                    valid_paths.append(
                        str(
                            image_path
                        )
                    )

                except Exception as exc:
                    print(
                        f"[CAV activation warning] "
                        f"{image_path}: {exc}"
                    )

    finally:
        handle.remove()

    if not vectors:
        raise RuntimeError(
            "No activations were extracted for CAV."
        )

    return (
        np.stack(
            vectors
        ),
        valid_paths,
    )


def train_cav(
    model,
    layer,
    concept_df,
    transform,
    torch,
    device,
):
    concept_df = concept_df[
        concept_df[
            "ultrasound_path"
        ].astype(str).str.len() > 0
    ].copy()

    # _cav_label is explicitly selected by the threshold/score-extreme policy;
    # when absent, retain the original threshold-defined C2 classes.
    label_col = "_cav_label" if "_cav_label" in concept_df.columns else "C2_automatic"
    positive = concept_df[concept_df[label_col] == 1]
    negative = concept_df[concept_df[label_col] == 0]

    if len(positive) < MIN_CAV_EXAMPLES_PER_CLASS:
        raise ValueError(
            "Not enough automatic irregular-shape examples "
            "for CAV training."
        )

    if len(negative) < MIN_CAV_EXAMPLES_PER_CLASS:
        raise ValueError(
            "Not enough automatic regular-shape examples "
            "for CAV training."
        )

    cav_df = pd.concat(
        [
            positive,
            negative,
        ],
        ignore_index=True,
    )

    X, valid_paths = extract_activation_matrix(
        model,
        layer,
        cav_df[
            "ultrasound_path"
        ].tolist(),
        transform,
        torch,
        device,
    )

    path_to_label = dict(
        zip(
            cav_df[
                "ultrasound_path"
            ].astype(str),
            cav_df[
                label_col
            ].astype(int),
        )
    )

    y = np.asarray(
        [
            path_to_label[
                str(path)
            ]
            for path in valid_paths
        ],
        dtype=int,
    )

    post_counts = np.bincount(y, minlength=2)
    if int(post_counts.min()) < MIN_CAV_EXAMPLES_PER_CLASS:
        raise ValueError(
            "After reading input ultrasound images, CAV has only "
            f"regular={post_counts[0]} and irregular={post_counts[1]} "
            f"examples (requires {MIN_CAV_EXAMPLES_PER_CLASS} each). "
            "Check CAV activation warnings and ultrasound file paths."
        )

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    clf.fit(
        X,
        y,
    )

    training_accuracy = float(
        clf.score(
            X,
            y,
        )
    )

    cav = (
        clf.coef_[0]
        .astype(
            np.float64
        )
    )

    norm = np.linalg.norm(
        cav
    )

    if norm <= EPS:
        raise RuntimeError(
            "Learned CAV has zero norm."
        )

    cav = cav / norm

    return {
        "cav": cav,
        "training_accuracy":
            training_accuracy,
        "n_examples":
            int(
                len(y)
            ),
        "n_positive":
            int(
                (y == 1).sum()
            ),
        "n_negative":
            int(
                (y == 0).sum()
            ),
    }


def tcav_on_images(
    model,
    layer,
    image_paths,
    cav,
    transform,
    torch,
    device,
):
    """
    DenseNet-121 has ONE output logit representing malignancy.

    Directional derivative:
        gradient(malignant_logit) dot CAV

    TCAV score:
        fraction of images with positive directional derivative.
    """
    activation_holder = {}

    def hook_fn(
        module,
        inputs,
        output,
    ):
        activation_holder[
            "activation"
        ] = output

        output.retain_grad()

    handle = layer.register_forward_hook(
        hook_fn
    )

    directional_derivatives = []
    gradient_vectors = []
    valid_paths = []

    try:
        for image_path in image_paths:
            try:
                tensor = (
                    load_ultrasound_tensor(
                        Path(
                            image_path
                        ),
                        transform,
                    )
                    .unsqueeze(0)
                    .to(device)
                )

                model.zero_grad(
                    set_to_none=True
                )

                activation_holder.clear()

                output = model(
                    tensor
                )

                malignant_logit = (
                    output
                    .view(-1)[0]
                )

                activation = (
                    activation_holder.get(
                        "activation"
                    )
                )

                if activation is None:
                    raise RuntimeError(
                        "Target-layer hook did not capture activation."
                    )

                malignant_logit.backward()

                grad = activation.grad

                if grad is None:
                    raise RuntimeError(
                        "No gradient available at DenseNet target layer."
                    )

                grad_vector = (
                    pooled_vector_from_tensor(
                        grad
                    )[0]
                    .detach()
                    .cpu()
                    .numpy()
                )

                if (
                    grad_vector.shape[0]
                    != cav.shape[0]
                ):
                    raise ValueError(
                        "Gradient dimension does not match CAV dimension."
                    )

                directional = float(
                    np.dot(
                        grad_vector,
                        cav,
                    )
                )

                gradient_vectors.append(grad_vector)

                directional_derivatives.append(
                    directional
                )

                valid_paths.append(
                    str(
                        image_path
                    )
                )

            except Exception as exc:
                print(
                    f"[TCAV warning] "
                    f"{image_path}: {exc}"
                )

    finally:
        handle.remove()

    if not directional_derivatives:
        raise RuntimeError(
            "No valid TCAV directional derivatives were computed."
        )

    derivatives = np.asarray(
        directional_derivatives,
        dtype=float,
    )

    tcav_score = float(
        np.mean(
            derivatives > 0
        )
    )

    return {
        "tcav_score":
            tcav_score,
        "mean_directional_derivative":
            float(
                np.mean(
                    derivatives
                )
            ),
        "median_directional_derivative":
            float(
                np.median(
                    derivatives
                )
            ),
        "n_images":
            int(
                len(
                    derivatives
                )
            ),
        "directional_derivatives":
            derivatives,
        "valid_paths":
            valid_paths,
        "gradient_vectors": np.stack(gradient_vectors),
    }


def make_cav_training_examples(pool: pd.DataFrame):
    """Select stable, pathology-independent, balanced regular/irregular CAVs.

    First try the calibrated C2 threshold. If it yields too few positives or
    negatives, label the lowest/highest 25% of training-only C2 scores as
    *score-extreme* concepts. The fallback has a different interpretation and
    is clearly recorded in the output. Never use classifier test patients.
    """
    work = pool.drop_duplicates(subset=["ultrasound_path"]).copy()
    work = work[np.isfinite(pd.to_numeric(work["C2_shape_score"],
                                          errors="coerce"))].copy()
    positives = work[work["C2_automatic"] == 1].copy()
    negatives = work[work["C2_automatic"] == 0].copy()
    min_n = MIN_CAV_EXAMPLES_PER_CLASS
    if len(positives) >= min_n and len(negatives) >= min_n:
        method = "calibrated_C2_threshold"
    elif (len(work) >= 2 * min_n and
          work["C2_shape_score"].nunique() >= 2 * min_n):
        method = "continuous_C2_score_extremes"
        n_each = min(len(work) // 2,
                     max(min_n, int(len(work) * CAV_EXTREME_FRACTION)))
        sorted_work = work.sort_values("C2_shape_score")
        negatives = sorted_work.iloc[:n_each].copy()
        positives = sorted_work.iloc[-n_each:].copy()
        if (negatives["C2_shape_score"].max() >=
                positives["C2_shape_score"].min()):
            raise ValueError("Low/high C2 score groups overlap: no defensible concept separation")
    else:
        raise ValueError(
            f"CAV concept pool has regular={len(negatives)}, "
            f"irregular={len(positives)}, total={len(work)}. "
            f"Need at least {min_n} per class, or at least {2 * min_n} "
            "distinct-score examples for the predeclared score-extreme groups."
        )
    if BALANCE_CAV_CLASSES:
        n = min(len(positives), len(negatives))
        positives = positives.sample(n, random_state=RANDOM_STATE)
        negatives = negatives.sample(n, random_state=RANDOM_STATE)
    positives["_cav_label"] = 1
    negatives["_cav_label"] = 0
    selected = pd.concat([positives, negatives], ignore_index=True)
    selected = selected.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    selected["cav_selection_method"] = method
    return selected, method


# ======================================================================
# REPEATED, BALANCED CAVs + MATCHED RANDOM-LABEL CONTROLS
# ======================================================================

def _repeat_cav_fit(X, y, random_state):
    """Normalize logistic coefficient, oriented toward positive concept label."""
    clf = LogisticRegression(max_iter=3000, class_weight="balanced",
                             random_state=int(random_state))
    clf.fit(X, y)
    direction = np.asarray(clf.coef_[0], dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if not np.isfinite(length) or length <= EPS:
        raise ValueError("Invalid CAV norm")
    return direction / length, clf


def _repeat_tcav_summary(values):
    """Descriptive percentile interval over CAV resamplings (NOT patient CI)."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"mean": None, "sd": None, "ci95_low": None,
                "ci95_high": None, "n": 0, "mean_plus_minus_sd": "NA"}
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else None
    # Bootstrap the mean across CAV resampling runs. Conditional on the fixed
    # concept pool and held-out patients; repeated runs are not independent patients.
    rng = np.random.default_rng(RANDOM_STATE + 818)
    boot_means = np.mean(rng.choice(a, size=(5000, len(a)), replace=True), axis=1)
    low, high = map(float, np.quantile(boot_means, [0.025, 0.975]))
    return {"mean": mean, "sd": sd, "ci95_low": low,
            "ci95_high": high, "n": len(a),
            "mean_plus_minus_sd": f"{mean:.4f} +/- {sd:.4f}" if sd is not None else "NA"}


def _paired_control_pvalue(real, control, seed):
    """Two-sided paired sign-flip p-value for TCAV vs matched random controls.

    This is a Monte Carlo test for the *difference across sampling runs*, not a
    patient-level inferential test; replicate CAVs share a fixed source pool.
    """
    diffs = np.asarray(real, dtype=float) - np.asarray(control, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 2:
        return None
    observed = abs(float(np.mean(diffs)))
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(TCAV_PERMUTATIONS):
        flips = rng.choice([-1.0, 1.0], size=len(diffs))
        exceed += abs(float(np.mean(diffs * flips))) >= observed - 1e-14
    return float((exceed + 1) / (TCAV_PERMUTATIONS + 1))


def run_repeated_cav_statistics(model, layer, selected, evaluation, original_tcav,
                                transform, torch, device):
    """Cache activation/gradient matrices; fit repeated balanced real/control CAVs.

    Controls permute concept labels WITHIN each balanced training subset. A
    patient-disjoint holdout from the CAV training pool is reserved for concept
    validation; classifier/TCAV held-out patients are never used to fit CAVs.
    """
    if not 30 <= int(N_CAV_REPEATS) <= 50:
        raise ValueError("N_CAV_REPEATS must be between 30 and 50")
    if not 0 < CAV_REPEAT_SAMPLE_FRACTION < 1:
        raise ValueError("CAV_REPEAT_SAMPLE_FRACTION must be between 0 and 1")
    if int(N_RANDOM_CONTROLS) < 1:
        raise ValueError("N_RANDOM_CONTROLS must be >= 1")

    rng = np.random.default_rng(RANDOM_STATE + 2718)
    source = selected.drop_duplicates(subset=["ultrasound_path"]).copy()
    X, paths = extract_activation_matrix(model, layer,
             source["ultrasound_path"].tolist(), transform, torch, device)
    source = source.set_index("ultrasound_path").loc[paths].reset_index()
    y = source["_cav_label"].to_numpy(dtype=int)
    patients = source["classifier_patient_id"].astype(str).to_numpy()
    if set(patients) & set(evaluation["classifier_patient_id"].astype(str)):
        raise RuntimeError("Leakage: CAV training patients also appear in TCAV evaluation")
    if len(np.unique(y)) != 2:
        raise ValueError("CAV source must contain both concept labels")

    # Patient-disjoint CAV validation split. All examples for a patient are held out.
    val_patients = set()
    for cls in (0, 1):
        candidates = np.unique(patients[y == cls])
        if len(candidates) >= 3:
            count = max(1, int(round(len(candidates) * CAV_VALIDATION_FRACTION)))
            count = min(count, len(candidates) - 2)
            val_patients.update(rng.choice(candidates, size=count, replace=False).tolist())
    train_mask = ~np.isin(patients, list(val_patients))
    valid_mask = ~train_mask
    if min(np.bincount(y[train_mask], minlength=2)) < MIN_CAV_EXAMPLES_PER_CLASS:
        raise ValueError("Not enough CAV training examples after patient-level validation holdout")
    if np.any(np.isin(patients[train_mask], patients[valid_mask])):
        raise RuntimeError("CAV training/validation patient overlap")

    # Gradients were computed ONCE on the fixed held-out images with the
    # original CAV; they are independent of which CAV is projected onto them.
    gradients = np.asarray(original_tcav["gradient_vectors"], dtype=np.float64)
    if gradients.shape[0] != len(original_tcav["valid_paths"]):
        raise RuntimeError("Gradient-image alignment error")
    eva = evaluation.set_index("ultrasound_path").loc[
        original_tcav["valid_paths"]].reset_index()
    pathology = eva["pathology_label"].to_numpy(dtype=int)

    train_idx = np.flatnonzero(train_mask)
    valid_idx = np.flatnonzero(valid_mask)
    pos_idx = train_idx[y[train_idx] == 1]
    neg_idx = train_idx[y[train_idx] == 0]
    n_each = max(MIN_CAV_EXAMPLES_PER_CLASS,
                 int(np.floor(min(len(pos_idx), len(neg_idx)) * CAV_REPEAT_SAMPLE_FRACTION)))
    n_each = min(n_each, len(pos_idx), len(neg_idx))
    if n_each < MIN_CAV_EXAMPLES_PER_CLASS:
        raise ValueError("Not enough examples for repeated balanced CAVs")

    rows, derivative_rows, sample_rows = [], [], []
    for repeat in range(1, int(N_CAV_REPEATS) + 1):
        indexes = np.r_[rng.choice(pos_idx, n_each, replace=False),
                        rng.choice(neg_idx, n_each, replace=False)]
        indexes = indexes[rng.permutation(len(indexes))]
        X_fit, y_fit = X[indexes], y[indexes]
        for ix in indexes:
            sample_rows.append({"repeat": repeat, "ultrasound_path": paths[ix],
                                "patient_id": patients[ix], "concept_label": int(y[ix])})

        for control_id in range(0, int(N_RANDOM_CONTROLS) + 1):
            is_control = control_id > 0
            # Random concept: permute balanced labels without changing images.
            labels = rng.permutation(y_fit) if is_control else y_fit.copy()
            cav, clf = _repeat_cav_fit(X_fit, labels, RANDOM_STATE + repeat * 97 + control_id)
            derivatives = gradients @ cav
            signs = derivatives > TCAV_SIGN_EPS
            val_acc = (float(clf.score(X[valid_idx], y[valid_idx]))
                       if len(valid_idx) and len(np.unique(y[valid_idx])) == 2
                       else np.nan)
            row = {"repeat": repeat, "type": "random_label_control" if is_control else "real_C2",
                   "control_id": control_id, "n_cav_examples": len(indexes),
                   "n_positive": n_each, "n_negative": n_each,
                   "cav_training_accuracy": float(clf.score(X_fit, labels)),
                   "cav_validation_accuracy": val_acc,
                   "overall_tcav": float(signs.mean()),
                   "benign_tcav": float(signs[pathology == 0].mean()) if (pathology == 0).any() else np.nan,
                   "malignant_tcav": float(signs[pathology == 1].mean()) if (pathology == 1).any() else np.nan,
                   "positive_derivatives": int(signs.sum()),
                   "n_test_images": int(len(signs)),
                   "mean_directional_derivative": float(derivatives.mean()),
                   "median_directional_derivative": float(np.median(derivatives))}
            rows.append(row)
            for k, (path, dd) in enumerate(zip(original_tcav["valid_paths"], derivatives)):
                derivative_rows.append({"repeat": repeat, "type": row["type"],
                                        "control_id": control_id, "ultrasound_path": path,
                                        "patient_id": str(eva.iloc[k]["classifier_patient_id"]),
                                        "pathology_label": int(pathology[k]),
                                        "directional_derivative": float(dd),
                                        "positive_direction": int(dd > TCAV_SIGN_EPS)})
        print(f"CAV repetition {repeat}/{N_CAV_REPEATS} completed")

    folder = OUTPUT_DIR / "TCAV_Repeated_Statistics"
    folder.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(folder / "cav_repetitions.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(folder / "cav_sample_audit.csv", index=False)
    pd.DataFrame(derivative_rows).to_csv(folder / "tcav_derivatives_all_repeats.csv", index=False)

    real = runs.loc[runs["control_id"] == 0].sort_values("repeat")
    control = runs.loc[runs["control_id"] > 0]
    # Average multiple controls per repetition to keep matching.
    matched = control.groupby("repeat", as_index=False)[
        ["overall_tcav", "benign_tcav", "malignant_tcav"]].mean().sort_values("repeat")
    records = []
    for label, field in [("overall", "overall_tcav"),
                         ("benign", "benign_tcav"),
                         ("malignant", "malignant_tcav")]:
        stats = _repeat_tcav_summary(real[field].to_numpy())
        null_stats = _repeat_tcav_summary(control[field].to_numpy())
        if not np.array_equal(real["repeat"].to_numpy(), matched["repeat"].to_numpy()):
            raise RuntimeError("Control repeats not aligned with real CAV repeats")
        p_value = _paired_control_pvalue(real[field].to_numpy(),
                                          matched[field].to_numpy(),
                                          RANDOM_STATE + 100 + len(records))
        records.append({"group": label, "mean_tcav": stats["mean"],
                        "sd_tcav": stats["sd"], "mean_tcav_plus_minus_sd": stats["mean_plus_minus_sd"],
                        "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"],
                        "random_control_mean": null_stats["mean"],
                        "random_control_sd": null_stats["sd"],
                        "control_comparison_p_value": p_value,
                        "n_repeats": stats["n"], "n_controls_per_repeat": int(N_RANDOM_CONTROLS),
                        "ci_method": "95% bootstrap interval for mean across CAV resampling runs",
                        "test_method": "paired two-sided sign-flip Monte Carlo"})
    report = pd.DataFrame(records)
    report.to_csv(folder / "tcav_statistical_summary.csv", index=False)

    # Wide publication-ready table, exactly as requested: one row per metric and
    # overall/benign/malignant results in separate columns.
    by_group = report.set_index("group")
    group_cols = [("overall", "Overall TCAV"),
                  ("benign", "Benign TCAV"),
                  ("malignant", "Malignant TCAV")]
    def fmt(value, decimals=4):
        return f"{float(value):.{decimals}f}" if pd.notna(value) else "NA"
    def wide_row(metric, accessor):
        return {"Metric": metric, **{column: accessor(by_group.loc[group])
                for group, column in group_cols}}

    wide_rows = [
        wide_row("Mean TCAV ± SD", lambda r: fmt(r["mean_tcav"]) + " ± " + fmt(r["sd_tcav"])),
        wide_row("95% bootstrap CI", lambda r: fmt(r["ci95_low"]) + "–" + fmt(r["ci95_high"])),
        wide_row("Random-control mean TCAV", lambda r: fmt(r["random_control_mean"])),
        wide_row("Random-control SD", lambda r: fmt(r["random_control_sd"])),
        wide_row("Control comparison p-value", lambda r: fmt(r["control_comparison_p_value"])),
        wide_row("CAV repetitions", lambda r: str(int(r["n_repeats"]))),
        wide_row("Random controls per repetition", lambda r: str(int(r["n_controls_per_repeat"]))),
    ]
    # CAV accuracy does not depend on diagnostic test subgroup. It is reported
    # in all columns with an explicit note to prevent confusion.
    for metric, typ, key in [
        ("CAV training accuracy (real C2)", "real_C2", "cav_training_accuracy"),
        ("CAV validation accuracy (real C2)", "real_C2", "cav_validation_accuracy"),
        ("CAV training accuracy (random control)", "random_label_control", "cav_training_accuracy"),
        ("CAV validation accuracy (random control)", "random_label_control", "cav_validation_accuracy"),
    ]:
        a = pd.to_numeric(runs.loc[runs["type"] == typ, key], errors="coerce").dropna().to_numpy()
        value = fmt(a.mean()) + " ± " + fmt(a.std(ddof=1)) if len(a) > 1 else "NA"
        wide_rows.append({"Metric": metric, **{col: value for _, col in group_cols}})
    wide = pd.DataFrame(wide_rows)
    wide.to_csv(folder / "tcav_paper_ready_table.csv", index=False, encoding="utf-8-sig")
    # Also provide a normal spreadsheet without needing matplotlib or PDF tools.
    try:
        with pd.ExcelWriter(folder / "tcav_statistical_results.xlsx", engine="openpyxl") as writer:
            wide.to_excel(writer, sheet_name="Paper Ready Table", index=False)
            report.to_excel(writer, sheet_name="TCAV Summary", index=False)
            runs.to_excel(writer, sheet_name="CAV Repetitions", index=False)
            pd.DataFrame(sample_rows).to_excel(writer, sheet_name="CAV Samples", index=False)
    except ImportError:
        warnings.warn("openpyxl unavailable: CSV reports saved; install openpyxl for XLSX")
    status = {"status": "completed", "n_repeats": int(N_CAV_REPEATS),
              "sample_per_class_per_repeat": int(n_each),
              "patient_disjoint_cav_validation": bool(len(valid_idx)),
              "cav_validation_n": int(len(valid_idx)),
              "note": "CIs describe repeated CAV sampling, not uncertainty over independent test patients. Random-label-control p-values are exploratory given repeated source-pool reuse.",
              "summary_csv": str(folder / "tcav_statistical_summary.csv"),
              "paper_ready_csv": str(folder / "tcav_paper_ready_table.csv"),
              "groups": report.to_dict(orient="records")}
    (folder / "tcav_statistics_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    # A concise, six-row publication table is displayed at the end of main(),
    # after all other messages, so it remains visible in the PyCharm console.
    return status




def print_tcav_paper_table(output_dir=None):
    """Print the EXACT requested six-row Markdown table to the Python console.

    This is printed as the final output of main(). All entries are read from
    the 40-CAV experiment's saved statistics; none are hard-coded.
    """
    root = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    folder = root / "TCAV_Repeated_Statistics"
    table_path = folder / "tcav_paper_ready_table.csv"
    status_path = folder / "tcav_statistics_status.json"

    print("\n" + "=" * 86, flush=True)
    print(" C2 / DENSENET-121 — TCAV STATISTICAL RESULTS (40 BALANCED CAVs)", flush=True)
    print("=" * 86, flush=True)
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "completed":
            print("Cannot print statistical table: " + status.get("reason", "analysis incomplete"),
                  flush=True)
            return False
    if not table_path.exists():
        print("Cannot print statistical table: missing " + str(table_path), flush=True)
        print("Check RUN_TCAV=True and the repeated-CAV analysis status.", flush=True)
        return False

    wide = pd.read_csv(table_path, encoding="utf-8-sig", dtype=str)
    columns = ["Metric", "Overall TCAV", "Benign TCAV", "Malignant TCAV"]
    metrics = ["Mean TCAV ± SD", "95% bootstrap CI",
               "Random-control mean TCAV", "Random-control SD",
               "Control comparison p-value", "CAV repetitions"]
    missing_columns = [column for column in columns if column not in wide.columns]
    if missing_columns:
        raise ValueError("Missing columns in TCAV paper table: " + str(missing_columns))
    if wide["Metric"].duplicated().any():
        raise ValueError("Duplicate metric names in TCAV paper table")
    actual = wide.set_index("Metric")
    missing_metrics = [metric for metric in metrics if metric not in actual.index]
    if missing_metrics:
        raise ValueError("Missing TCAV paper-table metrics: " + str(missing_metrics))
    actual = actual.loc[metrics, columns[1:]].fillna("NA")
    if actual.eq("NA").any().any():
        raise ValueError("TCAV statistical results include unavailable values")

    # Markdown pipe table appears directly in the PyCharm Run console, and can
    # be copied into a manuscript or this chat without further formatting.
    lines = ["| " + " | ".join(columns) + " |",
             "|---|---:|---:|---:|"]
    for metric, series in actual.iterrows():
        highlighted = ("**" + metric + "**" if metric in
                       {"Mean TCAV ± SD", "95% bootstrap CI", "Control comparison p-value"}
                       else metric)
        values = [str(series[column]) for column in columns[1:]]
        lines.append("| " + " | ".join([highlighted] + values) + " |")
    table = "\n".join(lines)
    print(table, flush=True)
    print("=" * 86, flush=True)
    print("95% CI: bootstrap of repeated CAVs (not independent patients).", flush=True)
    print("Control comparison: exploratory paired sign-flip p-value.", flush=True)
    print("Table saved to: " + str(folder / "tcav_console_table.md"), flush=True)
    (folder / "tcav_console_table.md").write_text(table + "\n", encoding="utf-8")
    (folder / "tcav_console_table.txt").write_text(table + "\n", encoding="utf-8")
    return True


def run_densenet121_tcav(
    concept_df: pd.DataFrame,
    classifier_metadata: pd.DataFrame,
    all_mask_features: pd.DataFrame = None,
    feature_stats: dict = None,
    c2_threshold: float = None,
):
    """Align all valid lesion masks to official classifier folds and run TCAV
    only on a truly classifier-held-out fold. Never fall back to C2's
    independent random split, because it does not track the CNN's training.

    Creates alignment CSVs and an explicit skipped status if insufficient.
    No pathology labels are used to select the CAV concept groups.
    """
    def save_skipped(reason, fold_diagnostics=None):
        summary = {"status": "skipped", "reason": str(reason),
                   "target_layer": TARGET_LAYER,
                   "required_examples_per_class": MIN_CAV_EXAMPLES_PER_CLASS,
                   "fold_diagnostics": fold_diagnostics or []}
        (OUTPUT_DIR / "tcav_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        warnings.warn("CAV/TCAV skipped: " + str(reason))
        if not SKIP_TCAV_IF_INSUFFICIENT:
            raise RuntimeError(str(reason))
        return summary

    # The original script only considered radiologist-annotated cases.
    # This excluded valid mask images and often left no irregular CAV cases.
    # Radiologist labels still calibrate the C2 threshold on the C2 TRAIN set.
    # All other masks are scored using those *fixed* train-derived settings.
    if all_mask_features is not None and feature_stats is not None and c2_threshold is not None:
        pool = all_mask_features.loc[all_mask_features["status"] == "ok"].copy()
        pool = apply_C2_score(pool, feature_stats)
        pool["C2_automatic"] = (pool["C2_shape_score"] >= c2_threshold).astype(int)
        pool_source = "all_valid_binary_masks_calibrated_using_C2_train_only"
    else:
        pool = concept_df.copy()
        pool_source = "radiologist_annotated_masks_only"

    pool[CASE_ID_COLUMN] = pool[CASE_ID_COLUMN].map(normalize_case_id)
    pool = pool.drop_duplicates(subset=[CASE_ID_COLUMN], keep="first")
    source_metadata = classifier_metadata.copy()
    source_metadata["case_id_classifier"] = (
        source_metadata["case_id_classifier"].map(normalize_case_id))
    ambiguous = source_metadata["case_id_classifier"].duplicated(keep=False)
    if ambiguous.any():
        repeated = source_metadata.loc[ambiguous, "case_id_classifier"].head(5).tolist()
        return save_skipped("Ambiguous classifier case IDs: " + repr(repeated))

    # Join by full canonical case ID, never by numeric-only patient suffix.
    # Use path and patient/fold metadata directly from the official image table.
    keys = ["case_id_classifier", DENSENET_FOLD_COLUMN,
            "patient_id_classifier", "ultrasound_path_classifier",
            "diagnosis_label"]
    lookup = source_metadata[keys].rename(columns={
        "case_id_classifier": CASE_ID_COLUMN,
        DENSENET_FOLD_COLUMN: "classifier_fold",
        "patient_id_classifier": "classifier_patient_id",
        "ultrasound_path_classifier": "cnn_ultrasound_path",
        "diagnosis_label": "pathology_label",
    })
    work = pool.merge(lookup, on=CASE_ID_COLUMN, how="left", validate="one_to_one",
                      indicator=True)
    work["match_status"] = np.where(work["_merge"] == "both", "matched", "unmatched")
    work["ultrasound_path"] = work["cnn_ultrasound_path"].fillna("")
    work["ultrasound_path"] = work["ultrasound_path"].astype(str)
    work.to_csv(OUTPUT_DIR / "tcav_concept_alignment_audit.csv", index=False)
    print(f"\nTCAV concept alignment: {int((work['match_status']=='matched').sum())} "
          f"of {len(work)} masks match BUS-BRA classification IDs.")
    if (work["match_status"] == "unmatched").any():
        print("Unmatched mask ID examples:",
              work.loc[work["match_status"] == "unmatched", CASE_ID_COLUMN].head(6).tolist())
        print("Official classifier ID examples:", lookup[CASE_ID_COLUMN].head(6).tolist())
    work = work.loc[(work["match_status"] == "matched") &
                    work["C2_shape_score"].notna() &
                    work["ultrasound_path"].str.len().gt(0)].copy()
    if work.empty:
        return save_skipped(
            "No verified image/mask pairs match BUS-BRA fold IDs after "
            "normalizing the documented mask_XXXXX-side <-> bus_XXXXX-side "
            "naming convention. Inspect tcav_concept_alignment_audit.csv "
            "for filename examples and check whether masks were renamed."
        )
    work["classifier_fold"] = work["classifier_fold"].astype(int)
    # Ensure every official patient belongs to only one classifier fold.
    if (work.groupby("classifier_patient_id")["classifier_fold"].nunique() > 1).any():
        return save_skipped("Official classifier patient IDs overlap across folds")
    counts_table = (work.groupby(["classifier_fold", "C2_automatic"])
                    .size().unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
                    .rename(columns={0:"regular",1:"irregular"}).reset_index())
    counts_table.to_csv(OUTPUT_DIR / "tcav_concept_counts_by_classifier_fold.csv", index=False)
    print("Concept counts by official classifier fold:\n" + counts_table.to_string(index=False))

    if TCAV_TEST_FOLD == "auto":
        candidates = [DENSENET_TEST_FOLD] + [f for f in range(1, 6) if f != DENSENET_TEST_FOLD]
    else:
        candidates = [int(TCAV_TEST_FOLD)]
    diagnostics = []
    selection = None
    for test_fold in candidates:
        checkpoint = (DENSENET_CHECKPOINT if test_fold == DENSENET_TEST_FOLD
                      else OUTPUT_DIR / "DenseNet121_5FoldCV" /
                      f"fold_{test_fold:02d}" / "densenet121_best.pt")
        heldout = work.loc[work["classifier_fold"] == test_fold].copy()
        training = work.loc[work["classifier_fold"] != test_fold].copy()
        # Guard against an incorrect or inconsistent CSV image/patient mapping.
        heldout_patients = set(heldout["classifier_patient_id"].astype(str))
        training = training.loc[~training["classifier_patient_id"].astype(str)
                                .isin(heldout_patients)].copy()
        rec = {"test_fold": test_fold, "checkpoint_exists": checkpoint.exists(),
               "n_heldout_images": len(heldout), "n_heldout_patients": len(heldout_patients),
               "n_cav_candidates": len(training),
               "cav_regular": int((training["C2_automatic"] == 0).sum()),
               "cav_irregular": int((training["C2_automatic"] == 1).sum())}
        if not checkpoint.exists():
            rec["reason"] = "checkpoint_missing"
        elif heldout.empty:
            rec["reason"] = "no_matched_concept_cases_in_test_fold"
        else:
            try:
                selected, method = make_cav_training_examples(training)
                rec["reason"] = "eligible"
                rec["selection_method"] = method
                selection = (test_fold, checkpoint, heldout, selected, method)
            except ValueError as exc:
                rec["reason"] = str(exc)
        diagnostics.append(rec)
        if selection is not None:
            break
    pd.DataFrame(diagnostics).to_csv(OUTPUT_DIR / "tcav_fold_eligibility.csv", index=False)
    if selection is None:
        return save_skipped(
            "No held-out classifier fold has both matching test masks and "
            f"at least {MIN_CAV_EXAMPLES_PER_CLASS} regular/irregular CAV examples. "
            "Inspect tcav_fold_eligibility.csv and tcav_concept_alignment_audit.csv.",
            diagnostics)

    test_fold, checkpoint, tcav_eval, selected, method = selection
    print(f"TCAV using checkpoint for held-out test fold {test_fold}: {checkpoint}")
    print(f"CAV selection: {method}; selected training cases={len(selected)}; "
          f"held-out TCAV test cases={len(tcav_eval)}")
    assert not (set(selected["classifier_patient_id"].astype(str)) &
                set(tcav_eval["classifier_patient_id"].astype(str)))
    assert not (set(selected["ultrasound_path"]) & set(tcav_eval["ultrasound_path"]))

    # Research transparency: the earlier 80/20 C2 calibration split was
    # generated independently of classifier folds. Its TRAIN subset may
    # include patients subsequently selected as the CNN held-out TEST fold.
    # This does not train the CNN on these patients, but it is not strict
    # end-to-end independence of concept-threshold calibration.
    c2_calibration_overlap_patients = 0
    if (SPLIT_COLUMN in concept_df.columns and
            CASE_ID_COLUMN in concept_df.columns):
        calibration = concept_df.loc[
            concept_df[SPLIT_COLUMN].astype(str).str.lower() == TRAIN_SPLIT_NAME
        ].copy()
        calibration[CASE_ID_COLUMN] = calibration[CASE_ID_COLUMN].map(normalize_case_id)
        calibration = calibration.merge(
            lookup[[CASE_ID_COLUMN, "classifier_patient_id"]],
            on=CASE_ID_COLUMN, how="left")
        calibration_patients = set(calibration["classifier_patient_id"].dropna().astype(str))
        evaluation_patients = set(tcav_eval["classifier_patient_id"].astype(str))
        c2_calibration_overlap_patients = len(calibration_patients & evaluation_patients)
        if c2_calibration_overlap_patients:
            warnings.warn(
                f"C2 threshold calibration included {c2_calibration_overlap_patients} "
                "patients from the selected classifier-held-out TCAV test fold. "
                "Classifier and CAV training still exclude held-out test patients, "
                "but end-to-end C2 threshold calibration is not strictly independent."
            )
    selected.to_csv(OUTPUT_DIR / "tcav_cav_training_examples.csv", index=False)
    tcav_eval.to_csv(OUTPUT_DIR / "tcav_heldout_evaluation_examples.csv", index=False)

    deps = import_deep_learning_dependencies()
    torch = deps["torch"]
    device = torch.device("cpu")  # consistent gradients/hooks on Apple and CUDA systems
    model = load_densenet121_checkpoint(deps=deps, device=device,
                                           checkpoint_path=checkpoint)
    layer = get_module_by_name(model, TARGET_LAYER)
    transform = build_tcav_transform(deps["transforms"])
    try:
        cav_result = train_cav(model, layer, selected, transform, torch, device)
        tcav_result = tcav_on_images(model, layer,
                                    tcav_eval["ultrasound_path"].tolist(),
                                    cav_result["cav"], transform, torch, device)
    except (ValueError, RuntimeError) as exc:
        return save_skipped("CAV/TCAV calculation failed: " + str(exc), diagnostics)

    # Refit 30-50 balanced CAVs; compare against matched random-label controls.
    # The fixed test-image gradients are reused across every CAV direction.
    try:
        repeated_stats = run_repeated_cav_statistics(
            model, layer, selected, tcav_eval, tcav_result, transform, torch, device)
    except Exception as exc:
        failure = {"status": "failed", "reason": str(exc),
                   "n_repeats_requested": int(N_CAV_REPEATS)}
        stats_folder = OUTPUT_DIR / "TCAV_Repeated_Statistics"
        stats_folder.mkdir(parents=True, exist_ok=True)
        (stats_folder / "tcav_statistics_status.json").write_text(
            json.dumps(failure, indent=2), encoding="utf-8")
        if REQUIRE_REPEATED_TCAV_SUCCESS:
            raise RuntimeError("Repeated CAV statistics failed. See "
                               "TCAV_Repeated_Statistics/tcav_statistics_status.json") from exc
        warnings.warn("Repeated CAV statistical analysis failed: " + str(exc))
        repeated_stats = failure

    np.save(OUTPUT_DIR / "C2_shape_CAV.npy", cav_result["cav"])
    predictions = pd.DataFrame({
        "ultrasound_path": tcav_result["valid_paths"],
        "directional_derivative": tcav_result["directional_derivatives"],
        "positive_direction": (tcav_result["directional_derivatives"] > 0).astype(int),
    })
    predictions = predictions.merge(tcav_eval[["ultrasound_path", CASE_ID_COLUMN,
                        "classifier_patient_id", "pathology_label", "C2_shape_score"]],
                        on="ultrasound_path", how="left", validate="many_to_one")
    predictions.to_csv(OUTPUT_DIR / "tcav_directional_derivatives.csv", index=False)
    # Distinguish test benign and malignant, if both groups are available.
    pathology_summary = {}
    for class_id, name in [(0, "benign"), (1, "malignant")]:
        group = predictions.loc[predictions["pathology_label"] == class_id]
        pathology_summary[name] = {
            "n_images": int(len(group)),
            "tcav_score": float(group["positive_direction"].mean()) if len(group) else None
        }
    summary = {"status": "completed", "model": "DenseNet-121",
               "checkpoint": str(checkpoint), "test_fold": int(test_fold),
               "target_layer": TARGET_LAYER, "target_output": "malignant_logit",
               "mask_pool_source": pool_source,
               "c2_calibration_overlap_with_tcav_test_patients":
                   c2_calibration_overlap_patients,
               "cav_selection_method": method,
               "cav_training_accuracy": cav_result["training_accuracy"],
               "cav_n_examples": cav_result["n_examples"],
               "cav_n_positive": cav_result["n_positive"],
               "cav_n_negative": cav_result["n_negative"],
               "tcav_score": tcav_result["tcav_score"],
               "mean_directional_derivative": tcav_result["mean_directional_derivative"],
               "median_directional_derivative": tcav_result["median_directional_derivative"],
               "tcav_n_images": tcav_result["n_images"],
               "tcav_by_pathology": pathology_summary,
               "repeated_cav_statistics": repeated_stats}
    (OUTPUT_DIR / "tcav_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ======================================================================
# MAIN
# ======================================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # This file appears immediately if the output folder is writable.
    (
        OUTPUT_DIR
        / "RUN_STARTED.txt"
    ).write_text(
        "C2 automatic-split pipeline started.\n",
        encoding="utf-8",
    )

    print("\n==================================================")
    print(" C2 SHAPE -> AUTO SPLIT -> ROC -> THRESHOLD -> TCAV")
    print("==================================================")

    print("\nBinary masks:")
    print(BINARY_DIR)

    print("\nUltrasound images:")
    print(ULTRASOUND_DIR)

    print("\nRadiologist annotations:")
    print(ANNOTATION_CSV)

    print("\nResults:")
    print(OUTPUT_DIR)

    # ----------------------------------------------------------
    # INPUT CHECKS
    # ----------------------------------------------------------

    if not BINARY_DIR.exists():
        raise FileNotFoundError(
            f"Binary-mask folder does not exist:\n{BINARY_DIR}"
        )

    if not ULTRASOUND_DIR.exists():
        raise FileNotFoundError(
            f"Ultrasound folder does not exist:\n{ULTRASOUND_DIR}"
        )

    if not ANNOTATION_CSV.exists():
        raise FileNotFoundError(
            f"Radiologist annotation CSV does not exist:\n"
            f"{ANNOTATION_CSV}"
        )

    # ----------------------------------------------------------
    # STAGE 1
    # Binary masks -> geometric features
    # ----------------------------------------------------------

    print("\n[1] Extracting geometric mask features...")

    masks_df = process_masks()

    masks_df.to_csv(
        OUTPUT_DIR
        / "00_mask_features_raw.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # STAGE 2
    # Load radiologist labels
    # ----------------------------------------------------------

    print("\n[2] Loading radiologist annotations...")

    annotations = load_annotations()

    annotations.to_csv(
        OUTPUT_DIR
        / "01_radiologist_annotations_loaded.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # STAGE 3
    # Merge masks + physician labels
    # ----------------------------------------------------------

    print("\n[3] Matching masks to radiologist annotations...")

    # ----------------------------------------------------------
    # Exact canonical-ID match first
    # ----------------------------------------------------------

    annotation_columns = [
        column
        for column in annotations.columns
        if column != "_numeric_case_key"
    ]

    merged = masks_df.merge(
        annotations[annotation_columns],
        on=CASE_ID_COLUMN,
        how="left",
        suffixes=("", "_annotation"),
    )

    merged["match_method"] = np.where(
        merged[RADIOLOGIST_COLUMN].isin([0, 1]),
        "canonical_case_id",
        "unmatched",
    )

    # ----------------------------------------------------------
    # Fallback: numeric ID match for still-unmatched cases.
    # Example: mask 'case001_tumor.png' <-> CSV case_id '001'
    # Only use numeric keys that are UNIQUE in the radiologist CSV,
    # to avoid ambiguous matches.
    # ----------------------------------------------------------

    unmatched_mask = ~merged[
        RADIOLOGIST_COLUMN
    ].isin([0, 1])

    numeric_ann = annotations[
        annotations["_numeric_case_key"].notna()
    ].copy()

    numeric_counts = numeric_ann[
        "_numeric_case_key"
    ].value_counts()

    unique_numeric_keys = set(
        numeric_counts[
            numeric_counts == 1
        ].index.tolist()
    )

    numeric_lookup = (
        numeric_ann[
            numeric_ann["_numeric_case_key"]
            .isin(unique_numeric_keys)
        ]
        .set_index("_numeric_case_key")
    )

    for row_index in merged.index[unmatched_mask]:

        numeric_key = merged.at[
            row_index,
            "_numeric_case_key",
        ]

        if pd.isna(numeric_key):
            continue

        numeric_key = int(numeric_key)

        if numeric_key not in numeric_lookup.index:
            continue

        ann_row = numeric_lookup.loc[
            numeric_key
        ]

        # Copy annotation columns into merged table.
        for column in annotations.columns:

            if column in {
                CASE_ID_COLUMN,
                "_numeric_case_key",
            }:
                continue

            if column in merged.columns:
                merged.at[
                    row_index,
                    column,
                ] = ann_row[column]
            elif f"{column}_annotation" in merged.columns:
                merged.at[
                    row_index,
                    f"{column}_annotation",
                ] = ann_row[column]
            else:
                merged.at[
                    row_index,
                    column,
                ] = ann_row[column]

        merged.at[
            row_index,
            "match_method",
        ] = "numeric_fallback"

    merged.to_csv(
        OUTPUT_DIR
        / "02_merged_masks_annotations.csv",
        index=False,
    )

    # Save an explicit unmatched table before continuing.
    unmatched = merged[
        ~merged[RADIOLOGIST_COLUMN].isin([0, 1])
    ].copy()

    unmatched.to_csv(
        OUTPUT_DIR
        / "02b_unmatched_cases.csv",
        index=False,
    )

    print(
        f"\nMatched by canonical ID: "
        f"{int((merged['match_method'] == 'canonical_case_id').sum())}"
    )

    print(
        f"Matched by numeric fallback: "
        f"{int((merged['match_method'] == 'numeric_fallback').sum())}"
    )

    print(
        f"Still unmatched: {len(unmatched)}"
    )

    if len(unmatched) > 0:
        print(
            "\nFirst unmatched mask IDs:"
        )
        print(
            unmatched[
                [
                    CASE_ID_COLUMN,
                    "binary_mask",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )

    valid = (
        (merged["status"] == "ok")
        & merged[
            RADIOLOGIST_COLUMN
        ].isin([0, 1])
    )

    analysis_df = merged.loc[
        valid
    ].copy()

    if len(analysis_df) == 0:
        raise RuntimeError(
            "No successfully processed masks matched valid "
            "radiologist annotations. Open "
            "'02b_unmatched_cases.csv' and compare its case IDs "
            "with '01_radiologist_annotations_loaded.csv'."
        )

    if (
        analysis_df[
            RADIOLOGIST_COLUMN
        ].nunique()
        < 2
    ):
        raise RuntimeError(
            "The matched radiologist annotations contain only one class. "
            "Both 0=regular and 1=irregular are required."
        )

    print(
        f"\nValid annotated cases: {len(analysis_df)}"
    )

    print(
        "\nRadiologist labels:"
    )

    print(
        analysis_df[
            RADIOLOGIST_COLUMN
        ]
        .value_counts()
        .sort_index()
    )

    # ----------------------------------------------------------
    # STAGE 4
    # CREATE OWN PATIENT-LEVEL SPLIT
    # ----------------------------------------------------------

    print(
        "\n[4] Creating automatic patient-level "
        "TRAIN/TEST split..."
    )

    # Ignore / overwrite any old split column from input.
    analysis_df = create_patient_level_split(
        analysis_df
    )

    # This is the script's own split file.
    analysis_df.to_csv(
        OUTPUT_DIR
        / "03_auto_patient_split.csv",
        index=False,
    )

    train_mask, test_mask = get_train_test_masks(
        analysis_df
    )

    train_df_raw = analysis_df.loc[
        train_mask
    ].copy()

    test_df_raw = analysis_df.loc[
        test_mask
    ].copy()

    # Absolute patient leakage check.
    train_patients = set(
        train_df_raw[
            PATIENT_ID_COLUMN
        ].astype(str)
    )

    test_patients = set(
        test_df_raw[
            PATIENT_ID_COLUMN
        ].astype(str)
    )

    patient_overlap = (
        train_patients
        & test_patients
    )

    if patient_overlap:
        raise RuntimeError(
            "Patient leakage detected after automatic splitting."
        )

    split_summary = pd.DataFrame(
        {
            "subset": [
                "train",
                "test",
            ],
            "n_cases": [
                len(train_df_raw),
                len(test_df_raw),
            ],
            "n_patients": [
                train_df_raw[
                    PATIENT_ID_COLUMN
                ].nunique(),
                test_df_raw[
                    PATIENT_ID_COLUMN
                ].nunique(),
            ],
            "regular_0": [
                int(
                    (
                        train_df_raw[
                            RADIOLOGIST_COLUMN
                        ] == 0
                    ).sum()
                ),
                int(
                    (
                        test_df_raw[
                            RADIOLOGIST_COLUMN
                        ] == 0
                    ).sum()
                ),
            ],
            "irregular_1": [
                int(
                    (
                        train_df_raw[
                            RADIOLOGIST_COLUMN
                        ] == 1
                    ).sum()
                ),
                int(
                    (
                        test_df_raw[
                            RADIOLOGIST_COLUMN
                        ] == 1
                    ).sum()
                ),
            ],
        }
    )

    split_summary.to_csv(
        OUTPUT_DIR
        / "04_split_summary.csv",
        index=False,
    )

    print("\nSplit summary:")
    print(split_summary.to_string(index=False))

    # ----------------------------------------------------------
    # STAGE 5
    # Fit feature normalization on TRAIN ONLY
    # ----------------------------------------------------------

    print(
        "\n[5] Fitting C2 feature normalization "
        "using TRAIN only..."
    )

    stats = fit_feature_stats(
        train_df_raw
    )

    with open(
        OUTPUT_DIR
        / "C2_feature_stats_train.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            stats,
            file,
            indent=2,
        )

    # Apply TRAIN normalization to TRAIN and TEST.
    analysis_df = apply_C2_score(
        analysis_df,
        stats,
    )

    analysis_df.to_csv(
        OUTPUT_DIR
        / "05_C2_continuous_scores.csv",
        index=False,
    )

    train_mask, test_mask = get_train_test_masks(
        analysis_df
    )

    train_df = analysis_df.loc[
        train_mask
    ].copy()

    test_df = analysis_df.loc[
        test_mask
    ].copy()

    # ----------------------------------------------------------
    # STAGE 6
    # ROC / Youden threshold from TRAIN only
    # ----------------------------------------------------------

    print(
        "\n[6] Estimating optimal C2 threshold "
        "from TRAIN radiologist labels..."
    )

    threshold_info = cross_validated_threshold(
        train_df
    )

    tau = float(
        threshold_info[
            "final_threshold"
        ]
    )

    print(
        f"\nFINAL THRESHOLD tau = {tau:.6f}"
    )

    # ----------------------------------------------------------
    # STAGE 7
    # Automatic annotation
    # ----------------------------------------------------------

    print(
        "\n[7] Creating automatic C2 annotation..."
    )

    analysis_df[
        "C2_automatic"
    ] = (
        analysis_df[
            "C2_shape_score"
        ]
        >= tau
    ).astype(int)

    analysis_df[
        "C2_automatic_text"
    ] = np.where(
        analysis_df[
            "C2_automatic"
        ] == 1,
        "irregular",
        "regular",
    )

    # Main automatic annotation file.
    final_csv = (
        OUTPUT_DIR
        / "C2_concept_results.csv"
    )

    analysis_df.to_csv(
        final_csv,
        index=False,
    )

    # A smaller, easier-to-read annotation-only file.
    automatic_annotation_columns = [
        CASE_ID_COLUMN,
        PATIENT_ID_COLUMN,
        SPLIT_COLUMN,
        RADIOLOGIST_COLUMN,
        "C2_shape_score",
        "C2_automatic",
        "C2_automatic_text",
    ]

    analysis_df[
        automatic_annotation_columns
    ].to_csv(
        OUTPUT_DIR
        / "C2_automatic_annotations.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # STAGE 8
    # Metrics and ROC
    # ----------------------------------------------------------

    print(
        "\n[8] Evaluating automatic concept..."
    )

    train_scored = analysis_df.loc[
        train_mask
    ].copy()

    test_scored = analysis_df.loc[
        test_mask
    ].copy()

    train_metrics = binary_metrics(
        train_scored[
            RADIOLOGIST_COLUMN
        ],
        train_scored[
            "C2_shape_score"
        ],
        tau,
    )

    save_roc_plot(
        train_scored[
            RADIOLOGIST_COLUMN
        ],
        train_scored[
            "C2_shape_score"
        ],
        tau,
        title="C2 irregular shape - TRAIN ROC",
        output_path=(
            OUTPUT_DIR
            / "C2_ROC_train.png"
        ),
    )

    results_summary = {
        "test_size_requested":
            float(TEST_SIZE),
        "patient_overlap":
            0,
        "threshold":
            tau,
        "threshold_method":
            threshold_info[
                "method"
            ],
        "fold_thresholds":
            threshold_info[
                "fold_thresholds"
            ],
        "train_metrics":
            train_metrics,
    }

    # Independent TEST evaluation.
    if len(test_scored) > 0:

        test_metrics = binary_metrics(
            test_scored[
                RADIOLOGIST_COLUMN
            ],
            test_scored[
                "C2_shape_score"
            ],
            tau,
        )

        results_summary[
            "test_metrics"
        ] = test_metrics

        save_confusion_matrix_figure(
            test_scored[RADIOLOGIST_COLUMN].to_numpy(dtype=int),
            (test_scored["C2_shape_score"].to_numpy(dtype=float) >= tau).astype(int),
            title="C2: independent held-out TEST patients",
            output_path=OUTPUT_DIR / "C2_confusion_matrix_test.png",
            class_names=("Regular", "Irregular"),
        )

        if (
            test_scored[
                RADIOLOGIST_COLUMN
            ].nunique()
            == 2
        ):
            save_roc_plot(
                test_scored[
                    RADIOLOGIST_COLUMN
                ],
                test_scored[
                    "C2_shape_score"
                ],
                tau,
                title="C2 irregular shape - TEST ROC",
                output_path=(
                    OUTPUT_DIR
                    / "C2_ROC_test.png"
                ),
            )
        else:
            print(
                "\nWARNING: TEST contains only one radiologist class. "
                "Classification metrics are saved, but TEST ROC/AUC "
                "cannot be interpreted normally."
            )

    with open(
        OUTPUT_DIR
        / "C2_threshold_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results_summary,
            file,
            indent=2,
        )

    # ----------------------------------------------------------
    # STAGE 9
    # EXPLICIT DENSENET-121 CLASSIFIER
    # ----------------------------------------------------------

    classifier_summary = None
    classifier_metadata = None

    if (
        TRAIN_DENSENET
        or RUN_TCAV
    ):

        print(
            "\n[9] DenseNet-121 "
            "benign/malignant classifier..."
        )

        (
            classifier_summary,
            classifier_metadata,
        ) = load_or_prepare_densenet121()

        results_summary[
            "densenet121"
        ] = classifier_summary

        with open(
            OUTPUT_DIR
            / "C2_threshold_metrics.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                results_summary,
                file,
                indent=2,
            )

    # ----------------------------------------------------------
    # STAGE 10 - ALL FIVE HELD-OUT CLASSIFIER TEST FOLDS
    # ----------------------------------------------------------
    # Run CV before optional TCAV; fold metrics are still saved if there are
    # too few annotated lesions for CAV training.
    if RUN_FIVE_FOLD_CLASSIFIER_CV and TRAIN_DENSENET:
        cv_summary = run_fivefold_densenet121_cv(classifier_summary)
        results_summary["densenet121_5fold_cv"] = cv_summary
        with open(OUTPUT_DIR / "C2_threshold_metrics.json", "w", encoding="utf-8") as file:
            json.dump(results_summary, file, indent=2)

    # ----------------------------------------------------------
    # STAGE 11
    # CAV / TCAV ON DENSENET-B0
    # ----------------------------------------------------------

    if RUN_TCAV:

        print(
            "\n[10] Running CAV / TCAV "
            "on DenseNet-121..."
        )

        tcav_summary = (
            run_densenet121_tcav(
                analysis_df,
                classifier_metadata,
                all_mask_features=masks_df,
                feature_stats=stats,
                c2_threshold=tau,
            )
        )

        results_summary[
            "tcav"
        ] = tcav_summary

        with open(
            OUTPUT_DIR
            / "C2_threshold_metrics.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                results_summary,
                file,
                indent=2,
            )

    # ----------------------------------------------------------
    # FINAL
    # ----------------------------------------------------------

    if RUN_TCAV and "tcav" in results_summary:
        print("\nCAV/TCAV status:", results_summary["tcav"].get("status", "unknown"))
        if results_summary["tcav"].get("status") == "skipped":
            print("Reason:", results_summary["tcav"].get("reason"))

    print("\n==================================================")
    print(" FINISHED SUCCESSFULLY")
    print("==================================================")

    print(
        f"\nOptimal threshold tau = {tau:.6f}"
    )

    print(
        "\nAutomatic annotation file:"
    )

    print(
        OUTPUT_DIR
        / "C2_automatic_annotations.csv"
    )

    print(
        "\nComplete concept results:"
    )

    print(
        final_csv
    )

    print(
        "\nPatient overlap between TRAIN and TEST = 0"
    )

    # Print the six requested TCAV statistics as the LAST output in the console.
    # This includes the actual numeric results, not placeholders such as "Calculated".
    if RUN_TCAV:
        if results_summary.get("tcav", {}).get("status") == "completed":
            print_tcav_paper_table()
        else:
            print("\nTCAV statistical table unavailable: TCAV stage did not complete.", flush=True)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        error_file = (
            OUTPUT_DIR
            / "PIPELINE_ERROR.txt"
        )

        error_file.write_text(
            "ERROR:\n"
            + str(exc)
            + "\n\nFULL TRACEBACK:\n"
            + traceback.format_exc(),
            encoding="utf-8",
        )

        print("\n==================================================")
        print(" PIPELINE STOPPED WITH AN ERROR")
        print("==================================================")

        print("\nError:")
        print(exc)

        print(
            "\nDetailed traceback saved to:"
        )

        print(
            error_file
        )

        raise

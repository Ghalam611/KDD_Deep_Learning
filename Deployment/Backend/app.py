# app.py
# FastAPI backend for a two-stage pipeline:
# Stage 1 (AE): Normal vs Attack using reconstruction error threshold
# Stage 2 (ANN): If Attack -> classify attack type (5 classes)
#
# This server also serves the frontend from ../Frontend as static files.

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras

# ----------------------------
# KDD CUP 99 schema (41 features)
# ----------------------------
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate"
]

# Default class mapping for 5-class labels (adjust if your training used different order)
CLASS_ID_TO_NAME = {
    0: "DoS",
    1: "Normal",
    2: "Probe",
    3: "R2L",
    4: "U2R",
}

# ----------------------------
# Paths (match your VS Code structure)
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent  # Deployment/Backend
PROJECT_ROOT = BASE_DIR.parent.parent  # Anomaly Detection (root)
DATA_DIR = PROJECT_ROOT / "Data"
MODELS_DIR = PROJECT_ROOT / "Models"
FRONTEND_DIR = PROJECT_ROOT / "Deployment" / "Frontend"

SAMPLES_CSV = DATA_DIR / "test_samples_15.csv"

AE_MODEL_PATH = MODELS_DIR / "BEST_MODEL_Model1_Baseline.keras"
AE_INFO_PATH = MODELS_DIR / "best_model_info.pkl"
PREPROCESS_PATH = MODELS_DIR / "preprocess.pkl"

# ANN can be either a .keras model, or a bundle .pkl, or both
ANN_MODEL_PATH = MODELS_DIR / "ann_baseline (1).keras"  # if your file has this exact name
ANN_BUNDLE_PATH = MODELS_DIR / "ann_baseline_bundle (1).pkl"

# ----------------------------
# Globals loaded on startup
# ----------------------------
app = FastAPI(title="Connection Attack Detector", version="1.0")

samples_df: Optional[pd.DataFrame] = None

preprocess = None
ae_model: Optional[keras.Model] = None
ann_model: Optional[keras.Model] = None

ae_threshold: Optional[float] = None

# Optional: ANN extras from bundle (label map, feature list, extra scaler, etc.)
ann_bundle: Dict[str, Any] = {}


# ----------------------------
# Helpers
# ----------------------------
def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_exists(path: Path, what: str) -> None:
    if not path.exists():
        raise RuntimeError(f"{what} not found: {path}")


def to_float32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def compute_reconstruction_error(ae: keras.Model, x: np.ndarray) -> np.ndarray:
    """
    Returns per-sample MSE reconstruction error.
    """
    recon = ae.predict(x, verbose=0)
    err = np.mean(np.square(x - recon), axis=1)
    return err


def get_threshold_from_info(info_obj: Any) -> Optional[float]:
    """
    Tries to extract a threshold value from best_model_info.pkl in a robust way.
    """
    if info_obj is None:
        return None

    # If it's a dict-like object
    if isinstance(info_obj, dict):
        for key in ["threshold", "best_threshold", "ae_threshold", "thresh", "percentile_threshold"]:
            if key in info_obj and isinstance(info_obj[key], (int, float, np.floating)):
                return float(info_obj[key])

        # Sometimes stored as nested dict
        for key in ["stage1", "autoencoder", "ae"]:
            if key in info_obj and isinstance(info_obj[key], dict):
                for sub in ["threshold", "best_threshold", "ae_threshold"]:
                    if sub in info_obj[key] and isinstance(info_obj[key][sub], (int, float, np.floating)):
                        return float(info_obj[key][sub])

    # If it's a simple number
    if isinstance(info_obj, (int, float, np.floating)):
        return float(info_obj)

    return None


def build_features_dataframe(row: pd.Series) -> pd.DataFrame:
    """
    Create a single-row DataFrame with the exact training schema (KDD_COLUMNS).
    """
    # If row already has these columns (named df)
    if all(c in row.index for c in KDD_COLUMNS):
        df1 = pd.DataFrame([row[KDD_COLUMNS].to_dict()])
        return df1

    # If row is positional (0..N)
    values = row.values.tolist()
    if len(values) < len(KDD_COLUMNS):
        raise ValueError(f"Sample has {len(values)} columns, expected at least {len(KDD_COLUMNS)}.")

    df1 = pd.DataFrame([values[:len(KDD_COLUMNS)]], columns=KDD_COLUMNS)
    return df1


def safe_json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


# ----------------------------
# API models
# ----------------------------
class PredictRequest(BaseModel):
    sample_index: int


# ----------------------------
# Static frontend serving
# ----------------------------
# Serve frontend assets under /static
# Root "/" serves index.html
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return safe_json_error(f"index.html not found in {FRONTEND_DIR}", status_code=500)
    return FileResponse(str(index_path))


# ----------------------------
# Startup loading
# ----------------------------
@app.on_event("startup")
def startup_event():
    global samples_df, preprocess, ae_model, ann_model, ae_threshold, ann_bundle

    # 1) Load samples CSV
    ensure_exists(SAMPLES_CSV, "Samples CSV")
    df = pd.read_csv(SAMPLES_CSV, header=None)

    # Your sample file might include label as last column (42 columns total)
    if df.shape[1] == len(KDD_COLUMNS) + 1:
        df.columns = KDD_COLUMNS + ["label"]
    elif df.shape[1] == len(KDD_COLUMNS):
        df.columns = KDD_COLUMNS
        df["label"] = None
    else:
        # If your file has an unexpected number of columns, keep it but warn via API errors later
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        if "label" not in df.columns:
            df["label"] = None

    samples_df = df

    # 2) Load preprocessing pipeline
    ensure_exists(PREPROCESS_PATH, "preprocess.pkl")
    preprocess = load_pickle(PREPROCESS_PATH)

    # 3) Load AE model
    ensure_exists(AE_MODEL_PATH, "AE model")
    ae_model = keras.models.load_model(str(AE_MODEL_PATH))

    # 4) Load AE threshold info (optional but recommended)
    if AE_INFO_PATH.exists():
        info_obj = load_pickle(AE_INFO_PATH)
        ae_threshold = get_threshold_from_info(info_obj)

    # Hard fallback if threshold was not found (you can replace with your known value)
    if ae_threshold is None:
        # If you already computed your 95th percentile threshold, put it here:
        ae_threshold = 0.0015858922197165702

    # 5) Load ANN (try bundle first, then .keras)
    ann_bundle = {}
    if ANN_BUNDLE_PATH.exists():
        ann_bundle = load_pickle(ANN_BUNDLE_PATH) or {}

        # Some bundles store the keras model object, some store a path, some store nothing.
        if isinstance(ann_bundle, dict):
            if "model" in ann_bundle and ann_bundle["model"] is not None:
                ann_model = ann_bundle["model"]
            elif "model_path" in ann_bundle and ann_bundle["model_path"]:
                mp = Path(ann_bundle["model_path"])
                if mp.exists():
                    ann_model = keras.models.load_model(str(mp))

            # Optional class map in bundle
            if "class_id_to_name" in ann_bundle and isinstance(ann_bundle["class_id_to_name"], dict):
                # Override global mapping if provided
                global CLASS_ID_TO_NAME
                CLASS_ID_TO_NAME = ann_bundle["class_id_to_name"]

    if ann_model is None and ANN_MODEL_PATH.exists():
        ann_model = keras.models.load_model(str(ANN_MODEL_PATH))

    if ann_model is None:
        # Stage 1 will still work, Stage 2 will return a clear message.
        print("[WARN] ANN model not loaded. Stage 2 (attack type) will be unavailable.")


# ----------------------------
# Endpoints
# ----------------------------
@app.get("/api/samples")
def api_samples():
    """
    Returns a list of small sample previews for the frontend dropdown.
    """
    if samples_df is None:
        return safe_json_error("Samples not loaded", status_code=500)

    out = []
    for i, row in samples_df.iterrows():
        # Preview shows a few key fields for quick selection
        preview_parts = []
        for key in ["protocol_type", "service", "flag", "src_bytes", "dst_bytes", "count"]:
            if key in samples_df.columns:
                preview_parts.append(str(row.get(key)))
        preview = ", ".join(preview_parts) if preview_parts else "N/A"

        gt_label = row.get("label", None)
        if isinstance(gt_label, float) and np.isnan(gt_label):
            gt_label = None

        out.append(
            {
                "id": int(i),
                "preview": preview,
                "gt_label": None if gt_label is None else str(gt_label),
            }
        )

    return {"samples": out}


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    """
    Two-stage prediction:
      - Stage 1: AE => Normal vs Attack using reconstruction error + threshold
      - Stage 2: ANN => Attack type (5 classes) if Attack
    """
    if samples_df is None:
        return safe_json_error("Samples not loaded", status_code=500)
    if preprocess is None or ae_model is None:
        return safe_json_error("Models not loaded (preprocess/AE)", status_code=500)

    idx = req.sample_index
    if idx < 0 or idx >= len(samples_df):
        raise HTTPException(status_code=400, detail=f"Invalid sample_index: {idx}")

    row = samples_df.iloc[idx]
    gt = row.get("label", None)
    if isinstance(gt, float) and np.isnan(gt):
        gt = None

    # Build 1-row DataFrame with correct schema
    try:
        df1 = build_features_dataframe(row)
    except Exception as e:
        return safe_json_error(f"Failed to build feature row: {e}", status_code=500)

    # Transform using preprocess.pkl (must match training)
    try:
        x = preprocess.transform(df1)  # could be sparse
        if hasattr(x, "toarray"):
            x = x.toarray()
        x = to_float32(x)
    except Exception as e:
        return safe_json_error(f"Preprocess transform failed: {e}", status_code=500)

    # Validate AE input dim
    expected_ae_dim = int(ae_model.input_shape[-1])
    if x.shape[1] != expected_ae_dim:
        return safe_json_error(
            f"AE expects {expected_ae_dim} features but got {x.shape[1]}. "
            f"Fix: ensure preprocess.pkl outputs the same feature set used in AE training.",
            status_code=500,
        )

    # Stage 1: AE reconstruction error
    try:
        errs = compute_reconstruction_error(ae_model, x)
        recon_err = float(errs[0])
    except Exception as e:
        return safe_json_error(f"AE prediction failed: {e}", status_code=500)

    thr = float(ae_threshold) if ae_threshold is not None else 0.0
    is_attack = recon_err > thr

    # Simple confidence proxy (optional): distance from threshold normalized
    # This is not a calibrated probability; it is just a heuristic indicator.
    conf = None
    try:
        conf = float(min(1.0, abs(recon_err - thr) / (thr + 1e-9)))
    except Exception:
        conf = None

    response: Dict[str, Any] = {
        "sample_index": int(idx),
        "ground_truth": None if gt is None else str(gt),
        "binary": "Attack" if is_attack else "Normal",
        "confidence": conf,
        "reconstruction_error": recon_err,
        "threshold": thr,
        "stage1": {
            "decision": "attack" if is_attack else "normal",
            "reconstruction_error": recon_err,
            "threshold": thr,
        },
    }

    # Stage 2: ANN attack type (only if attack)
    if is_attack:
        if ann_model is None:
            response["attack_type"] = "Unknown"
            response["attack_confidence"] = None
            response["stage2"] = {
                "attack_type": "Unknown",
                "confidence": None,
                "note": "ANN model is not loaded on the server.",
            }
            return response

        # ANN input dim check:
        expected_ann_dim = int(ann_model.input_shape[-1])

        # If ANN was trained on the same transformed space, we can feed x directly.
        # If ANN was trained on a different feature set, you must load and apply
        # the same preprocessing used for ANN training (e.g., scaler/selector).
        x_ann = x
        if x_ann.shape[1] != expected_ann_dim:
            return safe_json_error(
                f"ANN expects {expected_ann_dim} features but got {x_ann.shape[1]}. "
                f"Fix: use the same preprocessing pipeline used for ANN training, "
                f"or retrain ANN on the preprocess.pkl output space.",
                status_code=500,
            )

        try:
            probs = ann_model.predict(x_ann, verbose=0)[0]
            probs = np.asarray(probs, dtype=float)
            pred_id = int(np.argmax(probs))
            pred_name = CLASS_ID_TO_NAME.get(pred_id, f"Class_{pred_id}")
            pred_conf = float(np.max(probs))
        except Exception as e:
            return safe_json_error(f"ANN prediction failed: {e}", status_code=500)

        response["attack_type"] = pred_name
        response["attack_confidence"] = pred_conf
        response["stage2"] = {
            "attack_type": pred_name,
            "class_id": pred_id,
            "confidence": pred_conf,
        }

    return response

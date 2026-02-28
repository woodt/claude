"""
Train music genre classifiers.

Three modalities, each producing a saved model in --out_dir:

  metadata  Spotify/FMA numeric audio features (danceability, energy, tempo,
            etc.) → LightGBM or logistic regression. Runnable immediately
            after clean_metadata + make_splits, no audio files required.

  audio     OpenL3 mean-pooled embeddings → LightGBM or logistic regression.
            Requires extract_audio.py to have produced audio_embeddings.npz.

  fusion    Loads saved metadata and audio models, averages their softmax
            probabilities, and reports val macro F1 for all three variants.

Saved artefacts (all in --out_dir):
  label_encoder.joblib          — fitted LabelEncoder (genres → ints)
  metadata_scaler.joblib        — StandardScaler fitted on train metadata
  metadata_feature_cols.joblib  — list of feature column names used
  metadata_train_medians.joblib — per-column medians for NaN imputation
  metadata_{classifier}.joblib  — fitted metadata model
  audio_{classifier}.joblib     — fitted audio model

Usage:
  python -m src.models.train --modality metadata [options]
  python -m src.models.train --modality audio    [options]
  python -m src.models.train --modality fusion   [options]
"""

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Numeric features the metadata model can use. Columns absent from the CSV
# (e.g. Spotify features not present in FMA data) are silently dropped.
METADATA_FEATURE_COLS = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
    "duration_s",
    "popularity",
    "release_year",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_split(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "duration_ms" in df.columns and "duration_s" not in df.columns:
        df["duration_s"] = df["duration_ms"] / 1000.0
    if "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df.reset_index(drop=True)


def get_metadata_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Return only the requested feature columns that are present in df."""
    present = [c for c in feature_cols if c in df.columns]
    X = df[present].copy()
    return X.apply(pd.to_numeric, errors="coerce")


def fit_classifier(
    clf_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
):
    """Train and return a LightGBM or logistic regression classifier."""
    if clf_type == "lightgbm":
        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            class_weight="balanced",
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
    else:
        model = LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
        )
        model.fit(X_train, y_train)
    return model


def report_f1(model, X_val: np.ndarray, y_val: np.ndarray, label: str) -> None:
    score = f1_score(y_val, model.predict(X_val), average="macro")
    print(f"  {label} macro F1: {score:.4f}")


# ---------------------------------------------------------------------------
# Metadata modality
# ---------------------------------------------------------------------------


def train_metadata(args, out_dir: Path) -> None:
    train_df = load_split(args.train_csv)
    val_df = load_split(args.val_csv)

    # Fit label encoder on train genres; save for reuse by audio/fusion/evaluate
    le = LabelEncoder()
    le.fit(train_df["genre"])
    joblib.dump(le, out_dir / "label_encoder.joblib")
    print(f"Classes ({len(le.classes_)}): {list(le.classes_)}")

    # Build feature matrices
    X_train = get_metadata_X(train_df, METADATA_FEATURE_COLS)
    feature_cols = X_train.columns.tolist()
    train_medians = X_train.median()

    X_val = get_metadata_X(val_df, METADATA_FEATURE_COLS)[feature_cols]

    # Fit scaler on train; impute NaNs with train medians to avoid leakage
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.fillna(train_medians))
    X_val_s = scaler.transform(X_val.fillna(train_medians))

    joblib.dump(scaler, out_dir / "metadata_scaler.joblib")
    joblib.dump(feature_cols, out_dir / "metadata_feature_cols.joblib")
    joblib.dump(train_medians, out_dir / "metadata_train_medians.joblib")

    # Filter to tracks with a known genre
    train_mask = train_df["genre"].isin(le.classes_)
    val_mask = val_df["genre"].isin(le.classes_)
    y_train = le.transform(train_df.loc[train_mask, "genre"])
    y_val = le.transform(val_df.loc[val_mask, "genre"])
    X_train_s = X_train_s[train_mask]
    X_val_s = X_val_s[val_mask]

    print(
        f"Metadata model: {len(feature_cols)} features | "
        f"{len(le.classes_)} classes | "
        f"{len(y_train)} train / {len(y_val)} val tracks"
    )

    model = fit_classifier(args.classifier, X_train_s, y_train, X_val_s, y_val)
    report_f1(model, X_val_s, y_val, label="val")

    out_path = out_dir / f"metadata_{args.classifier}.joblib"
    joblib.dump(model, out_path)
    print(f"Saved -> {out_path}")


# ---------------------------------------------------------------------------
# Audio modality
# ---------------------------------------------------------------------------


def _load_embeddings(npz_path: str) -> tuple[dict[str, int], np.ndarray]:
    """Load embeddings.npz and return (track_id → row_index, embeddings array)."""
    data = np.load(npz_path, allow_pickle=True)
    id_to_idx = {str(tid): i for i, tid in enumerate(data["track_ids"])}
    return id_to_idx, data["embeddings"]


def _emb_matrix(
    df: pd.DataFrame,
    id_to_idx: dict[str, int],
    embeddings: np.ndarray,
    known_genres: set[str],
    le: LabelEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) arrays from embedding lookup; skip tracks with no embedding."""
    rows, labels = [], []
    for _, row in df.iterrows():
        tid = str(row["track_id"])
        genre = row.get("genre")
        if pd.isna(genre) or genre not in known_genres or tid not in id_to_idx:
            continue
        rows.append(embeddings[id_to_idx[tid]])
        labels.append(le.transform([genre])[0])
    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int32)


def train_audio(args, out_dir: Path) -> None:
    train_df = load_split(args.train_csv)
    val_df = load_split(args.val_csv)

    # Reuse label encoder from metadata run, or fit fresh
    le_path = out_dir / "label_encoder.joblib"
    if le_path.exists():
        le: LabelEncoder = joblib.load(le_path)
    else:
        le = LabelEncoder()
        le.fit(train_df["genre"])
        joblib.dump(le, le_path)

    id_to_idx, embeddings = _load_embeddings(args.embeddings)
    known = set(le.classes_)

    X_train, y_train = _emb_matrix(train_df, id_to_idx, embeddings, known, le)
    X_val, y_val = _emb_matrix(val_df, id_to_idx, embeddings, known, le)

    print(
        f"Audio model: {X_train.shape[1]}-dim embeddings | "
        f"{len(le.classes_)} classes | "
        f"{len(y_train)} train / {len(y_val)} val tracks"
    )

    model = fit_classifier(args.classifier, X_train, y_train, X_val, y_val)
    report_f1(model, X_val, y_val, label="val")

    out_path = out_dir / f"audio_{args.classifier}.joblib"
    joblib.dump(model, out_path)
    print(f"Saved -> {out_path}")


# ---------------------------------------------------------------------------
# Fusion: average probabilities from saved audio + metadata models
# ---------------------------------------------------------------------------


def train_fusion(args, out_dir: Path) -> None:
    val_df = load_split(args.val_csv)

    le: LabelEncoder = joblib.load(out_dir / "label_encoder.joblib")
    scaler: StandardScaler = joblib.load(out_dir / "metadata_scaler.joblib")
    feature_cols: list[str] = joblib.load(out_dir / "metadata_feature_cols.joblib")
    train_medians: pd.Series = joblib.load(out_dir / "metadata_train_medians.joblib")
    meta_model = joblib.load(out_dir / f"metadata_{args.classifier}.joblib")
    audio_model = joblib.load(out_dir / f"audio_{args.classifier}.joblib")

    id_to_idx, embeddings = _load_embeddings(args.embeddings)
    known = set(le.classes_)

    # Filter val set to tracks with both modalities and a known genre
    mask = val_df.apply(
        lambda r: (
            str(r["track_id"]) in id_to_idx
            and pd.notna(r.get("genre"))
            and r["genre"] in known
        ),
        axis=1,
    )
    df = val_df[mask].reset_index(drop=True)

    X_meta_raw = get_metadata_X(df, feature_cols)
    X_meta = scaler.transform(X_meta_raw.fillna(train_medians))
    X_audio = np.array(
        [embeddings[id_to_idx[str(tid)]] for tid in df["track_id"]],
        dtype=np.float32,
    )
    y = le.transform(df["genre"])

    prob_meta = meta_model.predict_proba(X_meta)
    prob_audio = audio_model.predict_proba(X_audio)
    prob_fused = (prob_meta + prob_audio) / 2.0

    f1_meta = f1_score(y, meta_model.predict(X_meta), average="macro")
    f1_audio = f1_score(y, audio_model.predict(X_audio), average="macro")
    f1_fused = f1_score(y, prob_fused.argmax(axis=1), average="macro")

    print(f"Fusion on {len(y)} val tracks with both modalities:")
    print(f"  metadata : {f1_meta:.4f}")
    print(f"  audio    : {f1_audio:.4f}")
    print(f"  fusion   : {f1_fused:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train music genre classifier")
    parser.add_argument(
        "--modality",
        choices=["metadata", "audio", "fusion"],
        required=True,
        help="Which model to train",
    )
    parser.add_argument("--train_csv", default="data/splits/train.csv")
    parser.add_argument("--val_csv", default="data/splits/val.csv")
    parser.add_argument(
        "--embeddings",
        default="data/processed/embeddings/audio_embeddings.npz",
        help="Path to .npz produced by extract_audio.py (required for audio/fusion)",
    )
    parser.add_argument(
        "--classifier",
        choices=["lightgbm", "logreg"],
        default="lightgbm",
        help="Classifier type",
    )
    parser.add_argument(
        "--out_dir",
        default="models",
        help="Directory to write saved models and artefacts",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    {"metadata": train_metadata, "audio": train_audio, "fusion": train_fusion}[
        args.modality
    ](args, out_dir)

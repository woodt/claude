"""
Evaluate a trained genre classifier on the held-out test split.

Reports:
  - Macro F1 (overall)
  - Per-genre precision, recall, F1 (sklearn classification_report)
  - Saves a row-normalised confusion matrix heatmap as a PNG

Works for all three modalities. For fusion, both metadata and audio models
must already be saved in --model_dir.

Saved outputs (in --model_dir):
  confusion_{modality}_{classifier}.png

Usage:
  python -m src.models.evaluate --modality metadata [options]
  python -m src.models.evaluate --modality audio    [options]
  python -m src.models.evaluate --modality fusion   [options]
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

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
# Helpers (mirrors train.py)
# ---------------------------------------------------------------------------


def load_split(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "duration_ms" in df.columns and "duration_s" not in df.columns:
        df["duration_s"] = df["duration_ms"] / 1000.0
    if "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df.reset_index(drop=True)


def get_metadata_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    present = [c for c in feature_cols if c in df.columns]
    X = df[present].copy()
    return X.apply(pd.to_numeric, errors="coerce")


def load_embeddings(npz_path: str) -> tuple[dict[str, int], np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    id_to_idx = {str(tid): i for i, tid in enumerate(data["track_ids"])}
    return id_to_idx, data["embeddings"]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
    out_path: Path,
) -> None:
    """Save a row-normalised (recall) confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    n = len(class_names)
    fig_size = max(8, n)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size - 1))

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.4,
    )
    ax.set_xlabel("Predicted genre", fontsize=12)
    ax.set_ylabel("True genre", fontsize=12)
    ax.set_title("Confusion matrix — row-normalised recall", fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved -> {out_path}")


def report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    le: LabelEncoder,
    tag: str,
    model_dir: Path,
) -> None:
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n{'=' * 60}")
    print(f"{tag}  |  test macro F1: {macro_f1:.4f}  ({len(y_true)} tracks)")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=le.classes_, digits=3))
    save_confusion_matrix(y_true, y_pred, le.classes_, model_dir / f"confusion_{tag}.png")


# ---------------------------------------------------------------------------
# Per-modality evaluation
# ---------------------------------------------------------------------------


def evaluate_metadata(args, model_dir: Path) -> None:
    test_df = load_split(args.test_csv)
    le: LabelEncoder = joblib.load(model_dir / "label_encoder.joblib")
    scaler: StandardScaler = joblib.load(model_dir / "metadata_scaler.joblib")
    feature_cols: list[str] = joblib.load(model_dir / "metadata_feature_cols.joblib")
    train_medians: pd.Series = joblib.load(model_dir / "metadata_train_medians.joblib")
    model = joblib.load(model_dir / f"metadata_{args.classifier}.joblib")

    known = set(le.classes_)
    test_df = test_df[test_df["genre"].isin(known)].reset_index(drop=True)

    X = get_metadata_X(test_df, feature_cols)
    X_s = scaler.transform(X.fillna(train_medians))
    y = le.transform(test_df["genre"])

    tag = f"metadata_{args.classifier}"
    report(y, model.predict(X_s), le, tag, model_dir)


def evaluate_audio(args, model_dir: Path) -> None:
    test_df = load_split(args.test_csv)
    le: LabelEncoder = joblib.load(model_dir / "label_encoder.joblib")
    model = joblib.load(model_dir / f"audio_{args.classifier}.joblib")

    id_to_idx, embeddings = load_embeddings(args.embeddings)
    known = set(le.classes_)

    rows, labels = [], []
    for _, row in test_df.iterrows():
        tid = str(row["track_id"])
        genre = row.get("genre")
        if pd.isna(genre) or genre not in known or tid not in id_to_idx:
            continue
        rows.append(embeddings[id_to_idx[tid]])
        labels.append(le.transform([genre])[0])

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    tag = f"audio_{args.classifier}"
    report(y, model.predict(X), le, tag, model_dir)


def evaluate_fusion(args, model_dir: Path) -> None:
    test_df = load_split(args.test_csv)
    le: LabelEncoder = joblib.load(model_dir / "label_encoder.joblib")
    scaler: StandardScaler = joblib.load(model_dir / "metadata_scaler.joblib")
    feature_cols: list[str] = joblib.load(model_dir / "metadata_feature_cols.joblib")
    train_medians: pd.Series = joblib.load(model_dir / "metadata_train_medians.joblib")
    meta_model = joblib.load(model_dir / f"metadata_{args.classifier}.joblib")
    audio_model = joblib.load(model_dir / f"audio_{args.classifier}.joblib")

    id_to_idx, embeddings = load_embeddings(args.embeddings)
    known = set(le.classes_)

    mask = test_df.apply(
        lambda r: (
            str(r["track_id"]) in id_to_idx
            and pd.notna(r.get("genre"))
            and r["genre"] in known
        ),
        axis=1,
    )
    df = test_df[mask].reset_index(drop=True)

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

    tag = f"fusion_{args.classifier}"
    report(y, prob_fused.argmax(axis=1), le, tag, model_dir)

    # Also print individual model scores for comparison
    f1_meta = f1_score(y, meta_model.predict(X_meta), average="macro")
    f1_audio = f1_score(y, audio_model.predict(X_audio), average="macro")
    f1_fused = f1_score(y, prob_fused.argmax(axis=1), average="macro")
    print(f"\nComparison on {len(y)} test tracks with both modalities:")
    print(f"  metadata : {f1_meta:.4f}")
    print(f"  audio    : {f1_audio:.4f}")
    print(f"  fusion   : {f1_fused:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate genre classifier on test split")
    parser.add_argument(
        "--modality",
        choices=["metadata", "audio", "fusion"],
        required=True,
    )
    parser.add_argument("--test_csv", default="data/splits/test.csv")
    parser.add_argument(
        "--embeddings",
        default="data/processed/embeddings/audio_embeddings.npz",
        help="Required for audio and fusion modalities",
    )
    parser.add_argument(
        "--classifier",
        choices=["lightgbm", "logreg"],
        default="lightgbm",
    )
    parser.add_argument("--model_dir", default="models")
    args = parser.parse_args()

    evaluate_fn = {
        "metadata": evaluate_metadata,
        "audio": evaluate_audio,
        "fusion": evaluate_fusion,
    }[args.modality]
    evaluate_fn(args, Path(args.model_dir))

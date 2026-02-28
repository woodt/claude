"""
Extract track-level audio embeddings using LAION-CLAP.

CLAP (Contrastive Language-Audio Pretraining) handles windowing and pooling
internally and returns a single 512-dim embedding per audio file.

On first run the pretrained checkpoint (~300 MB) is downloaded automatically.

Output: data/processed/embeddings/audio_embeddings.npz
  - 'track_ids'  : string array, shape (N,)
  - 'embeddings' : float32 array, shape (N, 512)

Supports incremental runs: if the output file already exists, tracks that
already have embeddings are skipped.

Usage:
  python -m src.features.extract_audio [options]
"""

import argparse
from pathlib import Path

import laion_clap
import numpy as np
import pandas as pd
from tqdm import tqdm


def load_model() -> laion_clap.CLAP_Module:
    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt()
    return model


def extract_embeddings(
    metadata_csv: str,
    audio_dir: str,
    out_file: str,
    batch_size: int = 32,
) -> None:
    """
    Extract CLAP embeddings for all tracks listed in a metadata CSV.

    Audio files are looked up at <audio_dir>/<track_id>.mp3 and, as a
    fallback, at the FMA subdirectory layout <audio_dir>/<track_id[:3]>/<track_id>.mp3.
    """
    df = pd.read_csv(metadata_csv)
    audio_dir = Path(audio_dir)
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load previously computed embeddings for incremental runs
    existing_ids: list[str] = []
    existing_embs: list[np.ndarray] = []
    if out_path.exists():
        data = np.load(out_path, allow_pickle=True)
        existing_ids = list(data["track_ids"])
        existing_embs = list(data["embeddings"])
        print(f"Resuming: {len(existing_ids)} embeddings already saved")

    already_done = set(existing_ids)
    todo = df[~df["track_id"].astype(str).isin(already_done)]

    # Resolve audio paths for remaining tracks
    pending: list[tuple[str, Path]] = []
    missing = 0
    for _, row in todo.iterrows():
        tid = str(row["track_id"])
        path = audio_dir / f"{tid}.mp3"
        if not path.exists():
            path = audio_dir / tid[:3] / f"{tid}.mp3"
        if not path.exists():
            missing += 1
            continue
        pending.append((tid, path))

    if not pending:
        print(f"Nothing to do (missing_audio={missing})")
        return

    print(f"Loading CLAP model...")
    model = load_model()

    new_ids: list[str] = []
    new_embs: list[np.ndarray] = []

    for i in tqdm(range(0, len(pending), batch_size), desc="Extracting"):
        batch = pending[i : i + batch_size]
        batch_ids = [tid for tid, _ in batch]
        batch_paths = [str(p) for _, p in batch]

        try:
            embs = model.get_audio_embedding_from_filelist(
                x=batch_paths, use_tensor=False
            )
            # embs: (batch, 512) float32 numpy array
            for tid, emb in zip(batch_ids, embs):
                new_ids.append(tid)
                new_embs.append(emb.astype(np.float32))
        except Exception as e:
            # Fall back to per-file extraction so one bad file doesn't lose the batch
            for tid, path in batch:
                try:
                    emb = model.get_audio_embedding_from_filelist(
                        x=[str(path)], use_tensor=False
                    )[0]
                    new_ids.append(tid)
                    new_embs.append(emb.astype(np.float32))
                except Exception as e2:
                    print(f"  [skip] {path.name}: {e2}")

    all_ids = existing_ids + new_ids
    all_embs = existing_embs + new_embs

    np.savez_compressed(
        out_path,
        track_ids=np.array(all_ids),
        embeddings=np.array(all_embs, dtype=np.float32),
    )
    print(
        f"Saved {len(all_ids)} embeddings -> {out_path}  "
        f"(new={len(new_ids)}, missing_audio={missing})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract CLAP audio embeddings")
    parser.add_argument(
        "--metadata_csv",
        default="data/processed/metadata.csv",
        help="CSV with track_id column (output of clean_metadata.py)",
    )
    parser.add_argument(
        "--audio_dir",
        default="data/processed/audio",
        help="Directory containing converted MP3 files (output of convert_audio.py)",
    )
    parser.add_argument(
        "--out_file",
        default="data/processed/embeddings/audio_embeddings.npz",
        help="Output .npz path",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of audio files to embed per CLAP forward pass",
    )
    args = parser.parse_args()

    extract_embeddings(
        args.metadata_csv,
        args.audio_dir,
        args.out_file,
        batch_size=args.batch_size,
    )

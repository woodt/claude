# Music Genre Classifier

Data pipeline for building a music genre classification model from audio and metadata.

## Setup

```bash
uv pip install -r requirements.txt
```

`convert_audio.py` also requires **ffmpeg** on your PATH.

Set the following environment variables before running any ingestion scripts:

| Variable | Required by |
|---|---|
| `SPOTIFY_CLIENT_ID` | `fetch_spotify.py` |
| `SPOTIFY_CLIENT_SECRET` | `fetch_spotify.py` |
| `DISCOGS_USER_TOKEN` | `fetch_discogs.py` |

## Pipeline order

```
fetch_spotify / fetch_fma  →  fetch_discogs  →  clean_metadata  →  convert_audio  →  make_splits
    →  extract_audio  →  train (metadata / audio / fusion)  →  evaluate
```

---

## src/data scripts

### fetch_spotify.py

Fetches track metadata and Spotify audio features from one or more playlist URLs.

```
python -m src.data.fetch_spotify <playlist_url> [<playlist_url> ...] [--out PATH]
```

| Argument | Default | Description |
|---|---|---|
| `playlists` (positional) | — | One or more Spotify playlist URLs |
| `--out` | `data/raw/metadata/spotify_raw.csv` | Output CSV path |

The `playlist` column in the output records the name of the source playlist as returned by the Spotify API. Tracks appearing in multiple playlists are deduplicated by `track_id`.

**Example:**
```bash
python -m src.data.fetch_spotify \
  "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M" \
  "https://open.spotify.com/playlist/37i9dQZF1DX4SavIkFsIhQ" \
  --out data/raw/metadata/spotify_raw.csv
```

---

### fetch_discogs.py

Enriches an existing metadata CSV with genre, style, year, and label data from Discogs. Searches by artist + title. Respects the Discogs rate limit (~60 req/min) via a configurable delay.

```
python -m src.data.fetch_discogs [--in_csv PATH] [--out_csv PATH] [--delay SECONDS]
```

| Argument | Default | Description |
|---|---|---|
| `--in_csv` | `data/raw/metadata/spotify_raw.csv` | Input metadata CSV |
| `--out_csv` | `data/raw/metadata/discogs_enriched.csv` | Output CSV with added columns |
| `--delay` | `1.0` | Seconds to wait between API calls |

Adds columns: `discogs_genres`, `discogs_styles`, `discogs_year`, `discogs_label`. Genres are pipe-separated when multiple are returned (e.g. `Rock|Pop`).

**Example:**
```bash
python -m src.data.fetch_discogs \
  --in_csv data/raw/metadata/spotify_raw.csv \
  --out_csv data/raw/metadata/discogs_enriched.csv \
  --delay 1.0
```

---

### fetch_fma.py

Downloads the Free Music Archive dataset (metadata and optionally audio). No API key required.

```
python -m src.data.fetch_fma [--subset {small,medium}] [--out_dir PATH] [--metadata_only]
```

| Argument | Default | Description |
|---|---|---|
| `--subset` | `small` | Audio subset: `small` (8k tracks, ~7 GB) or `medium` (25k tracks, ~22 GB) |
| `--out_dir` | `data/raw` | Root directory for downloads |
| `--metadata_only` | off | Download only metadata CSVs, skip audio files |

Saves a normalized `fma_metadata.csv` to `<out_dir>/metadata/`. Audio files are extracted into `<out_dir>/fma_small/` or `<out_dir>/fma_medium/` using FMA's subdirectory layout (`<first3digits>/<trackid>.mp3`).

**Examples:**
```bash
# Metadata only (fast, no large download)
python -m src.data.fetch_fma --metadata_only

# Full small subset
python -m src.data.fetch_fma --subset small --out_dir data/raw
```

---

### clean_metadata.py

Normalizes a raw metadata CSV: standardizes genre labels, cleans text fields for embedding, drops rare genres and duplicate tracks, and unifies numeric fields.

```
python -m src.data.clean_metadata [--in_csv PATH] [--out_csv PATH] [--min_genre_count N]
```

| Argument | Default | Description |
|---|---|---|
| `--in_csv` | `data/raw/metadata/discogs_enriched.csv` | Input CSV (from `fetch_discogs` or `fetch_fma`) |
| `--out_csv` | `data/processed/metadata.csv` | Output cleaned CSV |
| `--min_genre_count` | `50` | Drop genres with fewer than N tracks |

Accepts CSVs from any upstream source: resolves the genre column from `discogs_genres`, `genre`, or `genre_query` depending on which is present. Adds `title_clean`, `artist_clean`, and `album_clean` columns (lowercased, punctuation stripped) alongside the originals.

**Example:**
```bash
python -m src.data.clean_metadata \
  --in_csv data/raw/metadata/discogs_enriched.csv \
  --out_csv data/processed/metadata.csv \
  --min_genre_count 100
```

---

### convert_audio.py

Batch-converts audio files to a standardized MP3 format using ffmpeg. Runs conversions in parallel.

```
python -m src.data.convert_audio [--metadata_csv PATH] [--in_dir PATH] [--out_dir PATH]
                                  [--bitrate {128,192,320}] [--mono] [--workers N]
```

| Argument | Default | Description |
|---|---|---|
| `--metadata_csv` | `data/processed/metadata.csv` | CSV with `track_id` column |
| `--in_dir` | `data/raw/audio` | Directory containing source audio files |
| `--out_dir` | `data/processed/audio` | Directory for converted MP3s |
| `--bitrate` | `192` | Output bitrate in kbps: `128`, `192`, or `320` |
| `--mono` | off | Convert to mono (default: stereo) |
| `--workers` | `4` | Number of parallel ffmpeg processes |

Looks for source files at `<in_dir>/<track_id>.mp3` and also supports FMA's subdirectory layout (`<in_dir>/<track_id[:3]>/<track_id>.mp3`). Already-converted files are skipped.

**Example:**
```bash
python -m src.data.convert_audio \
  --in_dir data/raw/fma_small \
  --out_dir data/processed/audio \
  --bitrate 192 \
  --workers 8
```

---

### make_splits.py

Splits the cleaned metadata into train / val / test CSVs. Artists are assigned to exactly one split (no artist leakage across splits), with genre-stratified assignment.

```
python -m src.data.make_splits [--metadata_csv PATH] [--out_dir PATH]
                                [--train_ratio F] [--val_ratio F] [--seed N]
```

| Argument | Default | Description |
|---|---|---|
| `--metadata_csv` | `data/processed/metadata.csv` | Input cleaned metadata CSV |
| `--out_dir` | `data/splits` | Directory to write `train.csv`, `val.csv`, `test.csv` |
| `--train_ratio` | `0.70` | Fraction of artists assigned to train |
| `--val_ratio` | `0.15` | Fraction of artists assigned to val (remainder goes to test) |
| `--seed` | `42` | Random seed for reproducibility |

**Example:**
```bash
python -m src.data.make_splits \
  --metadata_csv data/processed/metadata.csv \
  --out_dir data/splits \
  --seed 42
```

---

## src/features scripts

### extract_audio.py

Extracts track-level 512-dim audio embeddings using LAION-CLAP. CLAP handles windowing and pooling internally, producing one embedding per file. Supports incremental runs (skips already-computed tracks). The pretrained checkpoint (~300 MB) is downloaded automatically on first run.

```
python -m src.features.extract_audio [--metadata_csv PATH] [--audio_dir PATH]
                                      [--out_file PATH] [--batch_size N]
```

| Argument | Default | Description |
|---|---|---|
| `--metadata_csv` | `data/processed/metadata.csv` | CSV with `track_id` column |
| `--audio_dir` | `data/processed/audio` | Directory of converted MP3s |
| `--out_file` | `data/processed/embeddings/audio_embeddings.npz` | Output `.npz` (keys: `track_ids`, `embeddings`) |
| `--batch_size` | `32` | Files per CLAP forward pass |

---

## src/models scripts

### train.py

Trains genre classifiers. Three modalities:

- **metadata** — Spotify/FMA numeric features (danceability, energy, tempo, etc.). Runnable immediately after `make_splits`, no audio files required.
- **audio** — OpenL3 mean-pooled embeddings. Requires `extract_audio.py` output.
- **fusion** — Loads saved metadata and audio models, averages softmax probabilities, reports val macro F1 for all three variants.

```
python -m src.models.train --modality {metadata,audio,fusion} [options]
```

| Argument | Default | Description |
|---|---|---|
| `--modality` | — | `metadata`, `audio`, or `fusion` |
| `--train_csv` | `data/splits/train.csv` | Training split |
| `--val_csv` | `data/splits/val.csv` | Validation split |
| `--embeddings` | `data/processed/embeddings/audio_embeddings.npz` | Required for `audio`/`fusion` |
| `--classifier` | `lightgbm` | `lightgbm` or `logreg` |
| `--out_dir` | `models` | Directory for saved models and artefacts |

**Recommended order:**
```bash
python -m src.models.train --modality metadata
python -m src.models.train --modality audio      # after extract_audio.py
python -m src.models.train --modality fusion     # after both above
```

---

### evaluate.py

Evaluates a trained classifier on the held-out test split. Reports macro F1, per-genre precision/recall/F1, and saves a row-normalised confusion matrix heatmap.

```
python -m src.models.evaluate --modality {metadata,audio,fusion} [options]
```

| Argument | Default | Description |
|---|---|---|
| `--modality` | — | `metadata`, `audio`, or `fusion` |
| `--test_csv` | `data/splits/test.csv` | Test split |
| `--embeddings` | `data/processed/embeddings/audio_embeddings.npz` | Required for `audio`/`fusion` |
| `--classifier` | `lightgbm` | Must match the classifier used in `train.py` |
| `--model_dir` | `models` | Directory containing saved models |

**Example:**
```bash
python -m src.models.evaluate --modality metadata
```

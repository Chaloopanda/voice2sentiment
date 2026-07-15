"""Optional frozen speech-SSL adapter baseline for journal ablations.

This script trains a tiny classifier on frozen WavLM/XLS-R/wav2vec embeddings.
It is intentionally optional because the base repo can run without transformers.
Install transformers to use it:
    pip install transformers
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    from research_config import DEFAULT_SAMPLE_RATE, EMOTION_LABELS, EMOTION_TO_ID, RESEARCH_ARTIFACTS_DIR
    from research_features import decode_audio_ffmpeg, feature_cache_key
except ImportError:  # pragma: no cover
    from .research_config import DEFAULT_SAMPLE_RATE, EMOTION_LABELS, EMOTION_TO_ID, RESEARCH_ARTIFACTS_DIR
    from .research_features import decode_audio_ffmpeg, feature_cache_key


def load_transformers():
    try:
        import torch
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "transformers and torch are required for train_ssl_adapter.py"
        ) from exc
    return torch, AutoModel, AutoProcessor


def embedding_for_row(row, processor, model, torch, cache_dir: Path, model_name: str):
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = feature_cache_key(row["segment_id"], f"ssl_{model_name}", DEFAULT_SAMPLE_RATE, 3.0)
    cache_path = cache_dir / f"{key}.npy"
    if cache_path.exists():
        return np.load(cache_path)

    waveform = decode_audio_ffmpeg(
        row["abs_path"],
        sample_rate=DEFAULT_SAMPLE_RATE,
        clip_seconds=3.0,
        offset_seconds=float(row.get("segment_start", 0.0)),
    )
    inputs = processor(
        waveform,
        sampling_rate=DEFAULT_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        hidden = outputs.last_hidden_state
        embedding = hidden.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
    np.save(cache_path, embedding)
    return embedding


def load_embeddings(df: pd.DataFrame, processor, model, torch, cache_dir: Path, model_name: str):
    x_rows = []
    y = []
    for index, row in df.iterrows():
        if index % 200 == 0:
            print(f"ssl embeddings {index}/{len(df)}")
        x_rows.append(embedding_for_row(row, processor, model, torch, cache_dir, model_name))
        y.append(EMOTION_TO_ID[row["emotion"]])
    return np.stack(x_rows), np.asarray(y, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen SSL adapter classifier")
    parser.add_argument("--splits", type=Path, default=RESEARCH_ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR / "models" / "ssl_adapter")
    parser.add_argument("--cache-dir", type=Path, default=RESEARCH_ARTIFACTS_DIR / "ssl_cache")
    parser.add_argument("--model-name", default="microsoft/wavlm-base-plus")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()

    torch, AutoModel, AutoProcessor = load_transformers()
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device)
    model.eval()

    df = pd.read_csv(args.splits)
    if args.max_per_class:
        frames = []
        for _, group in df.groupby(["split", "language", "emotion"], sort=False):
            frames.append(group.sample(min(len(group), args.max_per_class), random_state=42))
        df = pd.concat(frames, ignore_index=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    x_train, y_train = load_embeddings(train_df, processor, model, torch, args.cache_dir, args.model_name)
    x_test, y_test = load_embeddings(test_df, processor, model, torch, args.cache_dir, args.model_name)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256,),
                    activation="relu",
                    alpha=1e-4,
                    batch_size=64,
                    learning_rate_init=1e-3,
                    early_stopping=True,
                    random_state=42,
                    max_iter=80,
                ),
            ),
        ]
    )
    clf.fit(x_train, y_train)
    probs = clf.predict_proba(x_test)
    pred = np.argmax(probs, axis=1)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model_name": args.model_name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_test, pred, target_names=EMOTION_LABELS, zero_division=0, output_dict=True
        ),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.out / "ssl_adapter.pkl").open("wb") as handle:
        pickle.dump(clf, handle)

    pred_df = test_df.copy()
    pred_df["pred_emotion"] = [EMOTION_LABELS[i] for i in pred]
    for i, label in enumerate(EMOTION_LABELS):
        pred_df[f"prob_{label}"] = probs[:, i]
    pred_df.to_csv(args.out / "predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(
        confusion_matrix(y_test, pred, labels=list(range(len(EMOTION_LABELS)))),
        index=EMOTION_LABELS,
        columns=EMOTION_LABELS,
    ).to_csv(args.out / "confusion_matrix.csv")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

"""Merge acoustic and text branch outputs into RL-LARF training data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

try:
    from research_config import EMOTION_LABELS, LANGUAGE_LABELS, LANGUAGE_TO_ID, RESEARCH_ARTIFACTS_DIR
except ImportError:  # pragma: no cover
    from .research_config import EMOTION_LABELS, LANGUAGE_LABELS, LANGUAGE_TO_ID, RESEARCH_ARTIFACTS_DIR


def merge_predictions(audio_csv: Path, text_csv: Path, out_csv: Path) -> dict[str, object]:
    audio = pd.read_csv(audio_csv)
    text = pd.read_csv(text_csv)

    rename = {f"prob_{label}": f"audio_prob_{label}" for label in EMOTION_LABELS}
    rename["emotion"] = "true_emotion"
    audio = audio.rename(columns=rename)
    needed_audio = ["segment_id", "true_emotion", "duration", *[f"audio_prob_{label}" for label in EMOTION_LABELS]]
    needed_text = [
        "segment_id",
        "transcript",
        "detected_language",
        "asr_confidence",
        "sentiment",
        *[f"text_prob_{label}" for label in EMOTION_LABELS],
    ]
    missing = [col for col in needed_audio if col not in audio.columns] + [
        col for col in needed_text if col not in text.columns
    ]
    if missing:
        raise ValueError(f"missing columns for fusion merge: {missing}")

    merged = audio[needed_audio].merge(text[needed_text], on="segment_id", how="inner")
    for label in LANGUAGE_LABELS:
        merged[f"lang_prob_{label}"] = 0.05
    for idx, row in merged.iterrows():
        language = str(row.get("detected_language", "")).lower()
        if language in LANGUAGE_TO_ID:
            for label in LANGUAGE_LABELS:
                merged.at[idx, f"lang_prob_{label}"] = 0.05
            merged.at[idx, f"lang_prob_{language}"] = 0.90
        else:
            for label in LANGUAGE_LABELS:
                merged.at[idx, f"lang_prob_{label}"] = 1.0 / len(LANGUAGE_LABELS)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    return {"rows": len(merged), "out_csv": str(out_csv)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RL-LARF fusion training CSV")
    parser.add_argument(
        "--audio-predictions",
        type=Path,
        default=RESEARCH_ARTIFACTS_DIR / "models" / "logmel_bilstm" / "test_eval" / "predictions.csv",
    )
    parser.add_argument("--text-predictions", type=Path, default=RESEARCH_ARTIFACTS_DIR / "text_branch.csv")
    parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR / "fusion" / "fusion_dataset.csv")
    args = parser.parse_args()
    report = merge_predictions(args.audio_predictions, args.text_predictions, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

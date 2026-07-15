"""Extract reproducible ASR/text-branch predictions for RL-LARF.

This script is intentionally separate from training because full ASR over the
dataset can take hours on a 4 GB GPU. Use --limit for smoke tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import pandas as pd

try:
    from audio_text_model import AudioTextPredictor
    from fusion_larf import LexiconTextEmotionPredictor
    from research_config import EMOTION_LABELS, RESEARCH_ARTIFACTS_DIR
except ImportError:  # pragma: no cover
    from .audio_text_model import AudioTextPredictor
    from .fusion_larf import LexiconTextEmotionPredictor
    from .research_config import EMOTION_LABELS, RESEARCH_ARTIFACTS_DIR


def extract_rows(
    splits_csv: Path,
    out_csv: Path,
    split: str | None,
    limit: int | None,
    whisper_model_size: str,
) -> dict[str, object]:
    df = pd.read_csv(splits_csv)
    if split:
        df = df[df["split"] == split].copy()
    if limit:
        df = df.head(limit).copy()

    asr = AudioTextPredictor(model_size=whisper_model_size)
    text_model = LexiconTextEmotionPredictor()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, row in df.iterrows():
        print(f"text branch {len(rows) + 1}/{len(df)}: {row['rel_path']}")
        # Faster-Whisper accepts file paths; for segmented long clips, current
        # implementation transcribes the full source. The segment timings remain
        # in the output so a later version can cut temp clips if needed.
        transcript, asr_time, detected_language, lang_prob = asr.predict(row["abs_path"])
        sentiment, text_probs, text_conf = text_model.predict(transcript)
        result = {
            "segment_id": row["segment_id"],
            "source_id": row["source_id"],
            "split": row["split"],
            "true_emotion": row["emotion"],
            "language": row["language"],
            "duration": row["duration"],
            "segment_start": row["segment_start"],
            "segment_end": row["segment_end"],
            "transcript": transcript,
            "detected_language": detected_language,
            "asr_confidence": lang_prob,
            "asr_time": asr_time,
            "sentiment": sentiment,
            "text_confidence": text_conf,
        }
        for i, label in enumerate(EMOTION_LABELS):
            result[f"text_prob_{label}"] = float(text_probs[i])
        rows.append(result)

    pd.DataFrame(rows).to_csv(out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    return {"rows": len(rows), "out_csv": str(out_csv)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ASR/text branch predictions")
    parser.add_argument("--splits", type=Path, default=RESEARCH_ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR / "text_branch.csv")
    parser.add_argument("--split", choices=("train", "val", "test"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--whisper-model-size", default="large-v3-turbo")
    args = parser.parse_args()
    report = extract_rows(args.splits, args.out, args.split, args.limit, args.whisper_model_size)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

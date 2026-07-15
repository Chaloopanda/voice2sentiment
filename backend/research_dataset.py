"""Dataset audit and leakage-safe split utilities for the RL-LARF pipeline.

The script intentionally avoids librosa so it can run in a fresh environment.
Audio metadata is read through ffprobe and long-clip segmentation is represented
as CSV rows instead of physically rewriting audio files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from research_config import (
        AUDIO_EXTENSIONS,
        DEFAULT_DATASET_ROOT,
        DEFAULT_SEGMENT_HOP_SECONDS,
        DEFAULT_SEGMENT_SECONDS,
        EMOTION_LABELS,
        LANGUAGE_LABELS,
        LONG_CLIP_SECONDS,
        RESEARCH_ARTIFACTS_DIR,
        SHORT_CLIP_SECONDS,
    )
except ImportError:  # pragma: no cover - supports package-style execution
    from .research_config import (
        AUDIO_EXTENSIONS,
        DEFAULT_DATASET_ROOT,
        DEFAULT_SEGMENT_HOP_SECONDS,
        DEFAULT_SEGMENT_SECONDS,
        EMOTION_LABELS,
        LANGUAGE_LABELS,
        LONG_CLIP_SECONDS,
        RESEARCH_ARTIFACTS_DIR,
        SHORT_CLIP_SECONDS,
    )


MANIFEST_COLUMNS = [
    "rel_path",
    "abs_path",
    "language",
    "emotion",
    "extension",
    "bytes",
    "duration",
    "sample_rate",
    "channels",
    "content_hash",
    "is_readable",
    "quality_flags",
    "include",
    "exclude_reason",
]

SEGMENT_COLUMNS = [
    "segment_id",
    "source_id",
    "rel_path",
    "abs_path",
    "language",
    "emotion",
    "duration",
    "segment_start",
    "segment_end",
    "segment_index",
    "content_hash",
    "split",
]


@dataclass(frozen=True)
class AudioProbe:
    duration: float | None
    sample_rate: int | None
    channels: int | None
    error: str | None = None


def _to_project_path(path: Path) -> Path:
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def list_audio_files(dataset_root: Path) -> list[Path]:
    return sorted(
        p
        for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def infer_labels(dataset_root: Path, audio_path: Path) -> tuple[str, str]:
    parts = audio_path.relative_to(dataset_root).parts
    if len(parts) < 3:
        return "unknown", "unknown"
    return parts[0].lower(), parts[1].lower()


def blake2b_hash(path: Path, digest_size: int = 16) -> str:
    digest = hashlib.blake2b(digest_size=digest_size)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ffprobe_audio(path: Path, timeout: int = 20) -> AudioProbe:
    if shutil.which("ffprobe") is None:
        return AudioProbe(None, None, None, "ffprobe_not_found")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,channels:format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except Exception as exc:  # pragma: no cover - depends on local ffprobe
        return AudioProbe(None, None, None, repr(exc))

    if completed.returncode != 0:
        return AudioProbe(None, None, None, completed.stderr.strip()[:240])

    try:
        data = json.loads(completed.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        duration_raw = data.get("format", {}).get("duration")
        duration = None if duration_raw in (None, "N/A") else float(duration_raw)
        sample_rate = stream.get("sample_rate")
        channels = stream.get("channels")
        return AudioProbe(
            duration=duration,
            sample_rate=int(sample_rate) if sample_rate else None,
            channels=int(channels) if channels else None,
            error=None if duration is not None else "missing_duration",
        )
    except Exception as exc:
        return AudioProbe(None, None, None, f"probe_parse_error:{exc}")


def build_manifest(dataset_root: Path, workers: int = 8) -> pd.DataFrame:
    dataset_root = _to_project_path(dataset_root)
    files = list_audio_files(dataset_root)
    rows: list[dict[str, object]] = []

    def inspect(path: Path) -> dict[str, object]:
        language, emotion = infer_labels(dataset_root, path)
        probe = ffprobe_audio(path)
        flags: list[str] = []
        include = True
        exclude_reason = ""

        if language not in LANGUAGE_LABELS:
            flags.append("unknown_language")
            include = False
            exclude_reason = "unknown_language"
        if emotion not in EMOTION_LABELS:
            flags.append("unknown_emotion")
            include = False
            exclude_reason = exclude_reason or "unknown_emotion"
        if probe.error:
            flags.append(f"unreadable:{probe.error}")
            include = False
            exclude_reason = exclude_reason or "unreadable"
        if probe.duration is not None and probe.duration < SHORT_CLIP_SECONDS:
            flags.append("too_short")
            include = False
            exclude_reason = exclude_reason or "too_short"
        if probe.duration is not None and probe.duration > LONG_CLIP_SECONDS:
            flags.append("long_clip_segmented")

        return {
            "rel_path": str(path.relative_to(dataset_root)),
            "abs_path": str(path.resolve()),
            "language": language,
            "emotion": emotion,
            "extension": path.suffix.lower(),
            "bytes": path.stat().st_size,
            "duration": probe.duration if probe.duration is not None else "",
            "sample_rate": probe.sample_rate if probe.sample_rate is not None else "",
            "channels": probe.channels if probe.channels is not None else "",
            "content_hash": blake2b_hash(path),
            "is_readable": probe.error is None,
            "quality_flags": ";".join(flags),
            "include": include,
            "exclude_reason": exclude_reason,
        }

    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(inspect, path) for path in files]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if index % 2500 == 0:
                print(f"inspected {index}/{len(files)} files...")

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values("rel_path")
    df = mark_duplicate_policy(df)
    print(f"manifest built for {len(df)} files in {time.time() - started:.1f}s")
    return df


def mark_duplicate_policy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby("content_hash", dropna=False)

    for _, group in grouped:
        if len(group) == 1:
            continue

        labels = set(zip(group["language"], group["emotion"]))
        if len(labels) > 1:
            df.loc[group.index, "include"] = False
            df.loc[group.index, "exclude_reason"] = "cross_label_duplicate"
            df.loc[group.index, "quality_flags"] = group["quality_flags"].apply(
                lambda x: append_flag(x, "cross_label_duplicate")
            )
            continue

        keep_index = group.sort_values("rel_path").index[0]
        duplicate_indexes = [idx for idx in group.index if idx != keep_index]
        df.loc[duplicate_indexes, "include"] = False
        df.loc[duplicate_indexes, "exclude_reason"] = "exact_duplicate"
        df.loc[duplicate_indexes, "quality_flags"] = df.loc[
            duplicate_indexes, "quality_flags"
        ].apply(lambda x: append_flag(x, "exact_duplicate"))

    return df


def append_flag(existing: object, flag: str) -> str:
    existing_text = "" if pd.isna(existing) else str(existing)
    flags = [x for x in existing_text.split(";") if x]
    if flag not in flags:
        flags.append(flag)
    return ";".join(flags)


def build_segments(
    manifest: pd.DataFrame,
    segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
    hop_seconds: float = DEFAULT_SEGMENT_HOP_SECONDS,
    long_clip_seconds: float = LONG_CLIP_SECONDS,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    valid = manifest[manifest["include"].astype(str).str.lower().isin(["true", "1"])]

    for _, row in valid.iterrows():
        duration = float(row["duration"])
        source_id = row["content_hash"]
        starts = [0.0]
        if duration > long_clip_seconds:
            max_start = max(0.0, duration - segment_seconds)
            n = int(math.floor(max_start / hop_seconds)) + 1
            starts = [round(i * hop_seconds, 3) for i in range(n)]
            if starts[-1] < max_start:
                starts.append(round(max_start, 3))

        for index, start in enumerate(starts):
            end = round(min(duration, start + segment_seconds), 3)
            segment_id = f"{source_id}_{index:04d}"
            rows.append(
                {
                    "segment_id": segment_id,
                    "source_id": source_id,
                    "rel_path": row["rel_path"],
                    "abs_path": row["abs_path"],
                    "language": row["language"],
                    "emotion": row["emotion"],
                    "duration": duration,
                    "segment_start": start,
                    "segment_end": end,
                    "segment_index": index,
                    "content_hash": row["content_hash"],
                    "split": "",
                }
            )

    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def _group_level_frame(segments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source_id, group in segments.groupby("source_id"):
        first = group.iloc[0]
        rows.append(
            {
                "source_id": source_id,
                "language": first["language"],
                "emotion": first["emotion"],
                "label": f"{first['language']}__{first['emotion']}",
                "n_segments": len(group),
            }
        )
    return pd.DataFrame(rows)


def assign_splits(
    segments: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    scarce_class_min_groups: int = 3,
) -> tuple[pd.DataFrame, dict[str, object]]:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train/val/test sizes must sum to 1.0")

    group_df = _group_level_frame(segments)
    label_counts = group_df["label"].value_counts()
    scarce_labels = set(label_counts[label_counts < scarce_class_min_groups].index)

    scarce = group_df[group_df["label"].isin(scarce_labels)].copy()
    splittable = group_df[~group_df["label"].isin(scarce_labels)].copy()

    split_by_source: dict[str, str] = {source_id: "train" for source_id in scarce["source_id"]}

    if not splittable.empty:
        train_groups, temp_groups = train_test_split(
            splittable,
            train_size=train_size,
            random_state=random_state,
            stratify=splittable["label"],
        )

        relative_val = val_size / (val_size + test_size)
        temp_label_counts = temp_groups["label"].value_counts()
        stratify_temp = temp_groups["label"] if temp_label_counts.min() >= 2 else None
        val_groups, test_groups = train_test_split(
            temp_groups,
            train_size=relative_val,
            random_state=random_state,
            stratify=stratify_temp,
        )

        for source_id in train_groups["source_id"]:
            split_by_source[source_id] = "train"
        for source_id in val_groups["source_id"]:
            split_by_source[source_id] = "val"
        for source_id in test_groups["source_id"]:
            split_by_source[source_id] = "test"

    split_segments = segments.copy()
    split_segments["split"] = split_segments["source_id"].map(split_by_source).fillna("train")

    report = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "random_state": random_state,
        "scarce_class_min_groups": scarce_class_min_groups,
        "scarce_labels_train_only": sorted(scarce_labels),
        "n_source_groups": int(len(group_df)),
        "n_segment_rows": int(len(split_segments)),
    }
    return split_segments, report


def distribution_table(df: pd.DataFrame, index: Iterable[str]) -> pd.DataFrame:
    columns = list(index)
    if "split" in df.columns and df["split"].notna().any():
        return (
            df.groupby(["split", *columns])
            .size()
            .reset_index(name="count")
            .sort_values(["split", *columns])
        )
    return df.groupby(columns).size().reset_index(name="count").sort_values(columns)


def write_audit_artifacts(dataset_root: Path, out_dir: Path, workers: int) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(dataset_root, workers=workers)
    segments = build_segments(manifest)

    manifest_path = out_dir / "manifest.csv"
    segments_path = out_dir / "segments.csv"
    quality_path = out_dir / "quality_report.json"
    class_distribution_path = out_dir / "class_distribution.csv"

    manifest.to_csv(manifest_path, index=False, quoting=csv.QUOTE_MINIMAL)
    segments.to_csv(segments_path, index=False, quoting=csv.QUOTE_MINIMAL)
    distribution_table(manifest, ["language", "emotion"]).to_csv(
        class_distribution_path, index=False
    )

    quality = {
        "dataset_root": str(_to_project_path(dataset_root)),
        "manifest_rows": int(len(manifest)),
        "included_files": int(manifest["include"].astype(bool).sum()),
        "excluded_files": int((~manifest["include"].astype(bool)).sum()),
        "segment_rows": int(len(segments)),
        "exclude_reasons": manifest["exclude_reason"].replace("", "included").value_counts().to_dict(),
        "quality_flags": Counter(
            flag
            for value in manifest["quality_flags"].fillna("")
            for flag in str(value).split(";")
            if flag
        ),
    }
    quality["quality_flags"] = dict(quality["quality_flags"])
    quality_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")

    return {
        "manifest": str(manifest_path),
        "segments": str(segments_path),
        "quality_report": str(quality_path),
        "class_distribution": str(class_distribution_path),
    }


def write_split_artifacts(
    segments_path: Path,
    out_dir: Path,
    train_size: float,
    val_size: float,
    test_size: float,
    random_state: int,
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = pd.read_csv(segments_path)
    split_segments, report = assign_splits(
        segments,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
    )

    split_path = out_dir / "splits.csv"
    split_distribution_path = out_dir / "split_distribution.csv"
    split_report_path = out_dir / "split_report.json"

    split_segments.to_csv(split_path, index=False, quoting=csv.QUOTE_MINIMAL)
    distribution_table(split_segments, ["language", "emotion"]).to_csv(
        split_distribution_path, index=False
    )
    split_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "splits": str(split_path),
        "split_distribution": str(split_distribution_path),
        "split_report": str(split_report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RL-LARF dataset audit and split builder")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="Build manifest and segment CSVs")
    audit_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_ROOT)
    audit_parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR)
    audit_parser.add_argument("--workers", type=int, default=max(2, min(12, os.cpu_count() or 4)))

    split_parser = subparsers.add_parser("splits", help="Create leakage-safe train/val/test split")
    split_parser.add_argument("--segments", type=Path, default=RESEARCH_ARTIFACTS_DIR / "segments.csv")
    split_parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR)
    split_parser.add_argument("--train-size", type=float, default=0.70)
    split_parser.add_argument("--val-size", type=float, default=0.15)
    split_parser.add_argument("--test-size", type=float, default=0.15)
    split_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "audit":
        outputs = write_audit_artifacts(args.dataset, args.out, args.workers)
    else:
        outputs = write_split_artifacts(
            args.segments,
            args.out,
            args.train_size,
            args.val_size,
            args.test_size,
            args.seed,
        )
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

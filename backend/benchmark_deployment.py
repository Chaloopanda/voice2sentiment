"""Quantization and runtime benchmark utility for journal deployment tables."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

try:
    from research_config import RESEARCH_ARTIFACTS_DIR
    from research_features import load_or_compute_feature
    from train_research_models import SpecAugment
except ImportError:  # pragma: no cover
    from .research_config import RESEARCH_ARTIFACTS_DIR
    from .research_features import load_or_compute_feature
    from .train_research_models import SpecAugment


def convert_dynamic_tflite(keras_model_path: Path, out_path: Path) -> Path:
    model = tf.keras.models.load_model(
        keras_model_path,
        custom_objects={"SpecAugment": SpecAugment},
        compile=False,
    )
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
    converter._experimental_lower_tensor_list_ops = False
    tflite_model = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)
    return out_path


def load_benchmark_features(
    splits_csv: Path,
    feature_type: str,
    split: str,
    limit: int,
    cache_dir: Path,
    add_channel: bool,
) -> np.ndarray:
    df = pd.read_csv(splits_csv)
    df = df[df["split"] == split].head(limit).copy()
    features = [
        load_or_compute_feature(row, feature_type=feature_type, cache_dir=cache_dir / feature_type)
        for _, row in df.iterrows()
    ]
    x = np.stack(features).astype(np.float32)
    return x[..., np.newaxis] if add_channel else x


def benchmark_keras(model_path: Path, x: np.ndarray, warmup: int = 3) -> dict[str, float]:
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"SpecAugment": SpecAugment},
        compile=False,
    )
    for _ in range(warmup):
        model.predict(x[:1], verbose=0)
    started = time.time()
    model.predict(x, batch_size=1, verbose=0)
    elapsed = time.time() - started
    return {
        "model_size_mb": model_path.stat().st_size / 1024 / 1024,
        "n_samples": int(len(x)),
        "total_seconds": float(elapsed),
        "avg_seconds": float(elapsed / max(len(x), 1)),
    }


def benchmark_tflite(tflite_path: Path, x: np.ndarray, warmup: int = 3) -> dict[str, float]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_index = input_details[0]["index"]
    output_index = output_details[0]["index"]
    interpreter.resize_tensor_input(input_index, x[:1].shape, strict=False)
    interpreter.allocate_tensors()

    for _ in range(warmup):
        interpreter.set_tensor(input_index, x[:1])
        interpreter.invoke()
        interpreter.get_tensor(output_index)

    started = time.time()
    for sample in x:
        sample = sample[np.newaxis, ...]
        interpreter.resize_tensor_input(input_index, sample.shape, strict=False)
        interpreter.allocate_tensors()
        interpreter.set_tensor(input_index, sample)
        interpreter.invoke()
        interpreter.get_tensor(output_index)
    elapsed = time.time() - started
    return {
        "model_size_mb": tflite_path.stat().st_size / 1024 / 1024,
        "n_samples": int(len(x)),
        "total_seconds": float(elapsed),
        "avg_seconds": float(elapsed / max(len(x), 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Keras vs dynamic TFLite deployment")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=RESEARCH_ARTIFACTS_DIR / "splits.csv")
    parser.add_argument("--feature-type", choices=("mfcc", "logmel"), default="mfcc")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--cache-dir", type=Path, default=RESEARCH_ARTIFACTS_DIR / "feature_cache")
    parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR / "deployment_benchmark.json")
    args = parser.parse_args()

    add_channel = args.feature_type == "logmel"
    x = load_benchmark_features(args.splits, args.feature_type, args.split, args.limit, args.cache_dir, add_channel)
    tflite_path = args.model.with_suffix(".dynamic.tflite")
    convert_dynamic_tflite(args.model, tflite_path)
    report = {
        "keras": benchmark_keras(args.model, x),
        "tflite_dynamic": benchmark_tflite(tflite_path, x),
        "model": str(args.model),
        "tflite_model": str(tflite_path),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

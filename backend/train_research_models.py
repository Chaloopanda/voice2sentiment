"""Train and evaluate RL-LARF acoustic baselines.

Examples:
    python backend/train_research_models.py --model-kind mfcc_baseline --debug
    python backend/train_research_models.py --model-kind logmel_bilstm --epochs 40
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

try:
    from research_config import (
        DEFAULT_CLIP_SECONDS,
        DEFAULT_SAMPLE_RATE,
        EMOTION_LABELS,
        EMOTION_TO_ID,
        RESEARCH_ARTIFACTS_DIR,
    )
    from research_features import load_or_compute_feature
except ImportError:  # pragma: no cover
    from .research_config import (
        DEFAULT_CLIP_SECONDS,
        DEFAULT_SAMPLE_RATE,
        EMOTION_LABELS,
        EMOTION_TO_ID,
        RESEARCH_ARTIFACTS_DIR,
    )
    from .research_features import load_or_compute_feature


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


class SpecAugment(tf.keras.layers.Layer):
    def __init__(
        self,
        freq_mask_param: int = 8,
        time_mask_param: int = 24,
        num_masks: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_masks = num_masks

    def _mask_axis(self, inputs, axis: int, max_width: int):
        shape = tf.shape(inputs)
        axis_size = shape[axis]
        width = tf.random.uniform([], minval=0, maxval=max_width + 1, dtype=tf.int32)
        width = tf.minimum(width, axis_size)
        start_max = tf.maximum(axis_size - width + 1, 1)
        start = tf.random.uniform([], minval=0, maxval=start_max, dtype=tf.int32)
        positions = tf.range(axis_size)
        axis_mask = tf.logical_or(positions < start, positions >= start + width)
        mask_shape = [1, 1, 1, 1]
        mask_shape[axis] = axis_size
        mask = tf.reshape(tf.cast(axis_mask, inputs.dtype), mask_shape)
        return inputs * mask

    def call(self, inputs, training=None):
        if not training:
            return inputs
        outputs = inputs
        for _ in range(self.num_masks):
            outputs = self._mask_axis(outputs, axis=1, max_width=self.time_mask_param)
            outputs = self._mask_axis(outputs, axis=2, max_width=self.freq_mask_param)
        return outputs

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "freq_mask_param": self.freq_mask_param,
                "time_mask_param": self.time_mask_param,
                "num_masks": self.num_masks,
            }
        )
        return config


class MacroF1Checkpoint(tf.keras.callbacks.Callback):
    def __init__(self, x_val, y_val, filepath: Path):
        super().__init__()
        self.x_val = x_val
        self.y_true = np.argmax(y_val, axis=1)
        self.filepath = Path(filepath)
        self.best = -1.0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        probs = self.model.predict(self.x_val, verbose=0)
        pred = np.argmax(probs, axis=1)
        score = f1_score(self.y_true, pred, average="macro", zero_division=0)
        logs["val_macro_f1"] = score
        print(f" - val_macro_f1: {score:.4f}")
        if score > self.best:
            self.best = score
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.filepath)


def categorical_focal_loss(gamma: float = 2.0):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        modulation = tf.pow(1.0 - y_pred, gamma)
        return tf.reduce_sum(modulation * cross_entropy, axis=-1)

    return loss


def maybe_limit_debug(df: pd.DataFrame, max_per_class: int | None) -> pd.DataFrame:
    if not max_per_class:
        return df
    frames = []
    for _, group in df.groupby(["split", "language", "emotion"], sort=False):
        frames.append(group.sample(min(len(group), max_per_class), random_state=42))
    return pd.concat(frames, ignore_index=True)


def load_arrays(
    splits_csv: Path,
    split: str,
    feature_type: str,
    cache_dir: Path,
    max_per_class: int | None,
    sample_rate: int,
    clip_seconds: float,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(splits_csv)
    df = maybe_limit_debug(df, max_per_class)
    df = df[df["split"] == split].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no rows found for split={split}")

    x_values = []
    y_values = []
    for index, row in df.iterrows():
        if index % 500 == 0:
            print(f"loading {split} {index}/{len(df)}")
        feature = load_or_compute_feature(
            row,
            feature_type=feature_type,
            cache_dir=cache_dir / feature_type,
            sample_rate=sample_rate,
            clip_seconds=clip_seconds,
        )
        x_values.append(feature)
        y_values.append(EMOTION_TO_ID[row["emotion"]])

    x = np.stack(x_values).astype(np.float32)
    y = tf.keras.utils.to_categorical(y_values, num_classes=len(EMOTION_LABELS))
    return x, y, df


def build_mfcc_baseline(input_shape: tuple[int, ...]) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv1D(64, 3, padding="same", use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(128, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(len(EMOTION_LABELS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mfcc_conv1d_baseline")


def build_logmel_bilstm(input_shape: tuple[int, ...]) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*input_shape, 1))
    x = SpecAugment(name="spec_augment")(inputs)
    for filters in (32, 64):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)
        x = tf.keras.layers.Dropout(0.15)(x)
    shape = tf.keras.backend.int_shape(x)
    x = tf.keras.layers.Reshape((shape[1], shape[2] * shape[3]))(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.2)
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(EMOTION_LABELS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="logmel_cnn_bilstm")


def evaluate_model(model: tf.keras.Model, x, y, rows: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    probs = model.predict(x, batch_size=64, verbose=0)
    elapsed = time.time() - started
    y_true = np.argmax(y, axis=1)
    y_pred = np.argmax(probs, axis=1)

    report = classification_report(
        y_true,
        y_pred,
        target_names=EMOTION_LABELS,
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "avg_prediction_time_seconds": float(elapsed / max(len(rows), 1)),
        "n_samples": int(len(rows)),
        "classification_report": report,
    }

    pred_df = rows.copy()
    pred_df["true_emotion_id"] = y_true
    pred_df["pred_emotion_id"] = y_pred
    pred_df["pred_emotion"] = [EMOTION_LABELS[i] for i in y_pred]
    pred_df["pred_confidence"] = probs.max(axis=1)
    for idx, label in enumerate(EMOTION_LABELS):
        pred_df[f"prob_{label}"] = probs[:, idx]
    pred_df.to_csv(out_dir / "predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_LABELS))))
    pd.DataFrame(cm, index=EMOTION_LABELS, columns=EMOTION_LABELS).to_csv(
        out_dir / "confusion_matrix.csv"
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL-LARF acoustic baselines")
    parser.add_argument(
        "--splits",
        type=Path,
        default=RESEARCH_ARTIFACTS_DIR / "splits.csv",
        help="CSV generated by research_dataset.py splits",
    )
    parser.add_argument(
        "--model-kind",
        choices=("mfcc_baseline", "logmel_bilstm"),
        default="mfcc_baseline",
    )
    parser.add_argument("--out", type=Path, default=RESEARCH_ARTIFACTS_DIR / "models")
    parser.add_argument("--cache-dir", type=Path, default=RESEARCH_ARTIFACTS_DIR / "feature_cache")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--clip-seconds", type=float, default=DEFAULT_CLIP_SECONDS)
    parser.add_argument("--debug", action="store_true", help="Use a small per-class subset")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--focal-loss", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    max_per_class = args.max_per_class if args.max_per_class else (12 if args.debug else None)
    feature_type = "mfcc" if args.model_kind == "mfcc_baseline" else "logmel"
    run_dir = args.out / args.model_kind
    run_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, train_rows = load_arrays(
        args.splits,
        "train",
        feature_type,
        args.cache_dir,
        max_per_class,
        args.sample_rate,
        args.clip_seconds,
    )
    x_val, y_val, val_rows = load_arrays(
        args.splits,
        "val",
        feature_type,
        args.cache_dir,
        max_per_class,
        args.sample_rate,
        args.clip_seconds,
    )
    x_test, y_test, test_rows = load_arrays(
        args.splits,
        "test",
        feature_type,
        args.cache_dir,
        max_per_class,
        args.sample_rate,
        args.clip_seconds,
    )

    if args.model_kind == "logmel_bilstm":
        x_train = x_train[..., np.newaxis]
        x_val = x_val[..., np.newaxis]
        x_test = x_test[..., np.newaxis]
        model = build_logmel_bilstm(x_train.shape[1:3])
    else:
        model = build_mfcc_baseline(x_train.shape[1:])

    y_train_ids = np.argmax(y_train, axis=1)
    classes = np.arange(len(EMOTION_LABELS))
    weights = compute_class_weight("balanced", classes=classes, y=y_train_ids)
    class_weight = {int(cls): float(weight) for cls, weight in zip(classes, weights)}

    loss = categorical_focal_loss() if args.focal_loss else "categorical_crossentropy"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    model.summary()

    best_path = run_dir / "best_model.keras"
    callbacks = [
        MacroF1Checkpoint(x_val, y_val, best_path),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=8, restore_best_weights=False
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    (run_dir / "history.json").write_text(
        json.dumps({k: [float(v) for v in values] for k, values in history.history.items()}, indent=2),
        encoding="utf-8",
    )
    custom_objects = {"SpecAugment": SpecAugment} if args.model_kind == "logmel_bilstm" else None
    best_model = tf.keras.models.load_model(best_path, custom_objects=custom_objects)

    metrics = evaluate_model(best_model, x_test, y_test, test_rows, run_dir / "test_eval")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()

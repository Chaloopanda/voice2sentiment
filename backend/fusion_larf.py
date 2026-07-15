"""LARF and RL-LARF fusion logic.

The contextual-bandit controller is implemented as offline cost-sensitive action
selection: for each training sample, every fusion action is scored against the
known label, then a small classifier learns which action to choose from the
reliability context.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

try:
    from research_config import EMOTION_LABELS, EMOTION_TO_ID, LANGUAGE_LABELS, RESEARCH_ARTIFACTS_DIR
except ImportError:  # pragma: no cover
    from .research_config import EMOTION_LABELS, EMOTION_TO_ID, LANGUAGE_LABELS, RESEARCH_ARTIFACTS_DIR


RL_LARF_ACTIONS = (
    "audio_only",
    "text_only",
    "weighted_fusion",
    "confidence_fusion",
    "abstain_low_reliability",
)


def softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values - np.max(values)
    exp = np.exp(values)
    denom = np.sum(exp)
    if denom <= 0:
        return np.ones_like(values) / len(values)
    return (exp / denom).astype(np.float64)


def normalize_probs(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = np.clip(values, 0.0, 1.0)
    total = values.sum()
    if total <= 1e-12:
        return np.ones_like(values) / len(values)
    return values / total


def entropy(probs: np.ndarray) -> float:
    probs = normalize_probs(probs)
    return float(-np.sum(probs * np.log(probs + 1e-12)))


def reliability_from_entropy(probs: np.ndarray) -> float:
    max_entropy = math.log(len(probs))
    return float(np.clip(1.0 - entropy(probs) / max_entropy, 0.0, 1.0))


def disagreement_score(audio_probs: np.ndarray, text_probs: np.ndarray) -> float:
    audio_probs = normalize_probs(audio_probs)
    text_probs = normalize_probs(text_probs)
    return float(0.5 * np.sum(np.abs(audio_probs - text_probs)))


def confidence_fusion(
    audio_probs: np.ndarray,
    text_probs: np.ndarray,
    asr_confidence: float = 1.0,
    language_confidence: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    audio_probs = normalize_probs(audio_probs)
    text_probs = normalize_probs(text_probs)
    audio_rel = reliability_from_entropy(audio_probs)
    text_rel = reliability_from_entropy(text_probs) * np.clip(asr_confidence, 0.0, 1.0)
    text_rel *= np.clip(language_confidence, 0.25, 1.0)

    total = audio_rel + text_rel
    if total <= 1e-9:
        audio_weight = 0.5
    else:
        audio_weight = audio_rel / total
    text_weight = 1.0 - audio_weight
    fused = normalize_probs(audio_weight * audio_probs + text_weight * text_probs)
    return fused, {
        "audio_weight": float(audio_weight),
        "text_weight": float(text_weight),
        "audio_reliability": float(audio_rel),
        "text_reliability": float(text_rel),
    }


def apply_fusion_action(
    action: str,
    audio_probs: np.ndarray,
    text_probs: np.ndarray,
    asr_confidence: float,
    language_confidence: float,
) -> np.ndarray:
    audio_probs = normalize_probs(audio_probs)
    text_probs = normalize_probs(text_probs)
    if action == "audio_only":
        return audio_probs
    if action == "text_only":
        return text_probs
    if action == "weighted_fusion":
        return normalize_probs(0.55 * audio_probs + 0.45 * text_probs)
    if action == "confidence_fusion":
        return confidence_fusion(audio_probs, text_probs, asr_confidence, language_confidence)[0]
    if action == "abstain_low_reliability":
        return confidence_fusion(audio_probs, text_probs, asr_confidence, language_confidence)[0]
    raise ValueError(f"unknown fusion action: {action}")


@dataclass
class FusionInput:
    audio_probs: np.ndarray
    text_probs: np.ndarray
    language_probs: np.ndarray
    asr_confidence: float
    duration: float = 3.0


def context_features(item: FusionInput) -> np.ndarray:
    audio_probs = normalize_probs(item.audio_probs)
    text_probs = normalize_probs(item.text_probs)
    language_probs = normalize_probs(item.language_probs)
    features = np.concatenate(
        [
            audio_probs,
            text_probs,
            language_probs,
            np.array(
                [
                    reliability_from_entropy(audio_probs),
                    reliability_from_entropy(text_probs),
                    entropy(audio_probs),
                    entropy(text_probs),
                    disagreement_score(audio_probs, text_probs),
                    float(np.clip(item.asr_confidence, 0.0, 1.0)),
                    float(np.max(language_probs)),
                    float(np.max(audio_probs)),
                    float(np.max(text_probs)),
                    float(item.duration),
                ],
                dtype=np.float64,
            ),
        ]
    )
    return features.astype(np.float64)


class RLLARFController:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.classifier = RandomForestClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        )
        self.action_labels = list(RL_LARF_ACTIONS)
        self.class_counts: dict[int, int] = {}
        self.is_fit = False

    def _reward(
        self,
        action: str,
        probs: np.ndarray,
        y_true: int,
        asr_confidence: float,
        audio_text_disagreement: float,
    ) -> float:
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))
        correct = pred == y_true
        reward = 1.0 if correct else -0.15

        count = max(self.class_counts.get(y_true, 1), 1)
        rare_bonus = min(0.45, 1.0 / math.sqrt(count))
        if correct:
            reward += rare_bonus
        if not correct and conf >= 0.75:
            reward -= 0.45
        if action == "text_only" and asr_confidence < 0.60:
            reward -= 0.35
        if action == "weighted_fusion" and audio_text_disagreement > 0.65:
            reward -= 0.10
        if action == "abstain_low_reliability":
            low_reliability = conf < 0.45 or audio_text_disagreement > 0.72
            reward = 0.20 if low_reliability else -0.30
        return float(reward)

    def fit(self, inputs: list[FusionInput], y_true: np.ndarray) -> dict[str, object]:
        y_true = np.asarray(y_true, dtype=int)
        self.class_counts = {
            int(label): int(count) for label, count in zip(*np.unique(y_true, return_counts=True))
        }

        x_rows = []
        action_targets = []
        reward_rows = []
        for item, true_label in zip(inputs, y_true):
            language_conf = float(np.max(normalize_probs(item.language_probs)))
            disagreement = disagreement_score(item.audio_probs, item.text_probs)
            rewards = []
            for action in RL_LARF_ACTIONS:
                probs = apply_fusion_action(
                    action,
                    item.audio_probs,
                    item.text_probs,
                    item.asr_confidence,
                    language_conf,
                )
                rewards.append(
                    self._reward(action, probs, int(true_label), item.asr_confidence, disagreement)
                )
            x_rows.append(context_features(item))
            action_targets.append(int(np.argmax(rewards)))
            reward_rows.append(rewards)

        x = np.stack(x_rows)
        y = np.asarray(action_targets)
        self.classifier.fit(x, y)
        self.is_fit = True
        return {
            "n_samples": int(len(inputs)),
            "action_distribution": {
                self.action_labels[int(action)]: int(count)
                for action, count in zip(*np.unique(y, return_counts=True))
            },
            "avg_oracle_reward": float(np.mean(np.max(np.asarray(reward_rows), axis=1))),
        }

    def predict(self, item: FusionInput) -> dict[str, object]:
        language_conf = float(np.max(normalize_probs(item.language_probs)))
        if self.is_fit:
            action_index = int(self.classifier.predict(context_features(item).reshape(1, -1))[0])
            action = self.action_labels[action_index]
        else:
            action = "confidence_fusion"
        probs = apply_fusion_action(
            action,
            item.audio_probs,
            item.text_probs,
            item.asr_confidence,
            language_conf,
        )
        fused, weights = confidence_fusion(
            item.audio_probs,
            item.text_probs,
            item.asr_confidence,
            language_conf,
        )
        if action == "confidence_fusion":
            probs = fused
        reliability = float(np.max(probs) * (1.0 - 0.35 * disagreement_score(item.audio_probs, item.text_probs)))
        return {
            "action": action,
            "probs": normalize_probs(probs),
            "reliability": float(np.clip(reliability, 0.0, 1.0)),
            "weights": weights,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: str | Path) -> "RLLARFController":
        with Path(path).open("rb") as handle:
            controller = pickle.load(handle)
        return controller


class LexiconTextEmotionPredictor:
    """Small deterministic text branch for reproducible local demos.

    The research pipeline can later replace this with MuRIL/XLM-R/IndicBERT
    logits. Keeping this class simple avoids Gemini/API leakage in metrics.
    """

    POSITIVE = {
        "happy",
        "great",
        "good",
        "excellent",
        "excited",
        "love",
        "best",
        "खुश",
        "अच्छा",
        "बहुत अच्छा",
        "ভালো",
        "খুশি",
        "সুন্দর",
    }
    NEGATIVE = {
        "sad",
        "bad",
        "angry",
        "hate",
        "terrible",
        "fear",
        "afraid",
        "दुख",
        "बुरा",
        "डर",
        "गुस्सा",
        "খারাপ",
        "দুঃখ",
        "ভয়",
        "রাগ",
    }

    def predict(self, text: str) -> tuple[str, np.ndarray, float]:
        text_norm = (text or "").lower()
        pos = sum(1 for word in self.POSITIVE if word in text_norm)
        neg = sum(1 for word in self.NEGATIVE if word in text_norm)
        probs = np.full(len(EMOTION_LABELS), 0.08, dtype=np.float64)
        if pos > neg:
            probs[EMOTION_TO_ID["happy"]] = 0.60
            sentiment = "positive"
        elif neg > pos:
            probs[EMOTION_TO_ID["sad"]] = 0.32
            probs[EMOTION_TO_ID["angry"]] = 0.22
            probs[EMOTION_TO_ID["fear"]] = 0.18
            sentiment = "negative"
        else:
            probs[EMOTION_TO_ID["neutral"]] = 0.56
            sentiment = "neutral"
        probs = normalize_probs(probs)
        return sentiment, probs, float(np.max(probs))


def load_training_inputs(csv_path: Path) -> tuple[list[FusionInput], np.ndarray]:
    df = pd.read_csv(csv_path)
    audio_cols = [f"audio_prob_{label}" for label in EMOTION_LABELS]
    text_cols = [f"text_prob_{label}" for label in EMOTION_LABELS]
    missing = [col for col in audio_cols + text_cols if col not in df.columns]
    if missing:
        raise ValueError(f"fusion training CSV missing columns: {missing}")

    lang_cols = [f"lang_prob_{label}" for label in LANGUAGE_LABELS]
    has_lang = all(col in df.columns for col in lang_cols)
    inputs = []
    for _, row in df.iterrows():
        language_probs = (
            row[lang_cols].to_numpy(dtype=float)
            if has_lang
            else np.ones(len(LANGUAGE_LABELS), dtype=float) / len(LANGUAGE_LABELS)
        )
        inputs.append(
            FusionInput(
                audio_probs=row[audio_cols].to_numpy(dtype=float),
                text_probs=row[text_cols].to_numpy(dtype=float),
                language_probs=language_probs,
                asr_confidence=float(row.get("asr_confidence", 1.0)),
                duration=float(row.get("duration", 3.0)),
            )
        )
    y_true = df["true_emotion"].map(EMOTION_TO_ID).to_numpy(dtype=int)
    return inputs, y_true


def train_controller(data_csv: Path, out_path: Path, seed: int) -> dict[str, object]:
    inputs, y_true = load_training_inputs(data_csv)
    controller = RLLARFController(random_state=seed)
    train_report = controller.fit(inputs, y_true)
    y_action = []
    y_pred = []
    for item in inputs:
        result = controller.predict(item)
        y_action.append(result["action"])
        y_pred.append(int(np.argmax(result["probs"])))
    train_report["emotion_report_after_policy"] = classification_report(
        y_true,
        y_pred,
        target_names=EMOTION_LABELS,
        zero_division=0,
        output_dict=True,
    )
    train_report["chosen_policy_distribution"] = {str(k): int(v) for k, v in pd.Series(y_action).value_counts().items()}
    controller.save(out_path)
    return train_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL-LARF contextual-bandit fusion")
    parser.add_argument("--data", type=Path, required=True, help="Fusion training CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=RESEARCH_ARTIFACTS_DIR / "fusion" / "rl_larf_controller.pkl",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = train_controller(args.data, args.out, args.seed)
    report_path = args.out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"controller": str(args.out), "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()

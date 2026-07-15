from pathlib import Path

LANGUAGE_LABELS = ("english", "hindi", "bengali")
EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac")

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CLIP_SECONDS = 3.0
DEFAULT_SEGMENT_SECONDS = 3.0
DEFAULT_SEGMENT_HOP_SECONDS = 1.5
LONG_CLIP_SECONDS = 15.0
SHORT_CLIP_SECONDS = 1.0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "Audio_D"
RESEARCH_ARTIFACTS_DIR = Path(__file__).resolve().parent / "research_artifacts"

EMOTION_TO_ID = {label: index for index, label in enumerate(EMOTION_LABELS)}
ID_TO_EMOTION = {index: label for label, index in EMOTION_TO_ID.items()}
LANGUAGE_TO_ID = {label: index for index, label in enumerate(LANGUAGE_LABELS)}
ID_TO_LANGUAGE = {index: label for label, index in LANGUAGE_TO_ID.items()}

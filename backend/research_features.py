"""Audio feature extraction for research training scripts.

This module decodes audio through ffmpeg so MP3/WAV handling is consistent with
the API layer and independent of librosa. TensorFlow signal ops are used for
log-mel and MFCC features.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    from research_config import DEFAULT_CLIP_SECONDS, DEFAULT_SAMPLE_RATE
except ImportError:  # pragma: no cover
    from .research_config import DEFAULT_CLIP_SECONDS, DEFAULT_SAMPLE_RATE


def decode_audio_ffmpeg(
    path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
    offset_seconds: float = 0.0,
) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for research audio decoding")

    path = Path(path)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if offset_seconds > 0:
        cmd += ["-ss", f"{offset_seconds:.3f}"]
    cmd += [
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-t",
        f"{clip_seconds:.3f}",
        "-f",
        "f32le",
        "-",
    ]
    completed = subprocess.run(cmd, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="ignore")[:240])

    waveform = np.frombuffer(completed.stdout, dtype=np.float32)
    target_len = int(round(sample_rate * clip_seconds))
    if waveform.size == 0:
        raise RuntimeError("decoded waveform is empty")
    if waveform.size > target_len:
        waveform = waveform[:target_len]
    elif waveform.size < target_len:
        pad = target_len - waveform.size
        left = pad // 2
        waveform = np.pad(waveform, (left, pad - left), mode="constant")

    peak = np.max(np.abs(waveform))
    if peak > 1e-6:
        waveform = waveform / peak
    return waveform.astype(np.float32)


def log_mel_feature(
    waveform: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    frame_length: int = 400,
    frame_step: int = 160,
    fft_length: int = 512,
    n_mels: int = 64,
    lower_hz: float = 80.0,
) -> np.ndarray:
    audio = tf.convert_to_tensor(waveform, dtype=tf.float32)
    stft = tf.signal.stft(
        audio,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=tf.signal.hann_window,
        pad_end=False,
    )
    spectrogram = tf.square(tf.abs(stft))
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=n_mels,
        num_spectrogram_bins=spectrogram.shape[-1],
        sample_rate=sample_rate,
        lower_edge_hertz=lower_hz,
        upper_edge_hertz=sample_rate / 2.0,
    )
    mel = tf.matmul(spectrogram, mel_matrix)
    log_mel = tf.math.log(mel + 1e-6)
    return log_mel.numpy().astype(np.float32)


def mfcc_feature(
    waveform: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_mfcc: int = 40,
    n_mels: int = 64,
) -> np.ndarray:
    log_mel = log_mel_feature(waveform, sample_rate=sample_rate, n_mels=n_mels)
    mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :n_mfcc]
    return mfcc.numpy().astype(np.float32)


def feature_cache_key(
    segment_id: str,
    feature_type: str,
    sample_rate: int,
    clip_seconds: float,
) -> str:
    raw = f"{segment_id}|{feature_type}|{sample_rate}|{clip_seconds}".encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def load_or_compute_feature(
    row,
    feature_type: str,
    cache_dir: str | Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    clip_seconds: float = DEFAULT_CLIP_SECONDS,
) -> np.ndarray:
    cache_path = None
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = feature_cache_key(row["segment_id"], feature_type, sample_rate, clip_seconds)
        cache_path = cache_dir / f"{key}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    waveform = decode_audio_ffmpeg(
        row["abs_path"],
        sample_rate=sample_rate,
        clip_seconds=clip_seconds,
        offset_seconds=float(row.get("segment_start", 0.0)),
    )
    if feature_type == "mfcc":
        feature = mfcc_feature(waveform, sample_rate=sample_rate)
    elif feature_type == "logmel":
        feature = log_mel_feature(waveform, sample_rate=sample_rate)
    else:
        raise ValueError(f"unsupported feature_type: {feature_type}")

    if cache_path is not None:
        np.save(cache_path, feature)
    return feature

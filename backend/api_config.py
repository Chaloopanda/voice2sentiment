import os
import numpy as np
from dotenv import load_dotenv
import tensorflow as tf

try:
    import librosa
except ImportError:  # pragma: no cover - depends on deployment environment
    librosa = None

try:
    from research_features import decode_audio_ffmpeg
except ImportError:  # pragma: no cover
    decode_audio_ffmpeg = None

# --- OPTIMIZATION: SPLIT WORKLOADS (TF on CPU, Whisper on GPU) ---
# Hide the GPU from TensorFlow so it only uses the CPU
try:
    tf.config.set_visible_devices([], 'GPU')
    print("Traffic Control: TensorFlow restricted to CPU.")
except RuntimeError as e:
    print(e)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  

# --- Load Environment Variables ---
load_dotenv()

# --- Configuration Constants ---
SAMPLE_RATE = 22050
DURATION = 3  # seconds
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
N_MFCC = 40  # Number of MFCC features

def preprocess_audio(audio_source):
    """
    Converts raw audio (bytes or path) into the required MFCC feature array.
    Shared by both Emotion and Language models.
    """
    try:
        if librosa is not None:
            y, sr = librosa.load(audio_source, sr=SAMPLE_RATE)
        elif decode_audio_ffmpeg is not None:
            y = decode_audio_ffmpeg(
                audio_source,
                sample_rate=SAMPLE_RATE,
                clip_seconds=DURATION,
                offset_seconds=0.0,
            )
            sr = SAMPLE_RATE
        else:
            raise RuntimeError("librosa or ffmpeg fallback is required for audio preprocessing")

        if len(y) > SAMPLES_PER_TRACK:
            y = y[:SAMPLES_PER_TRACK]
        else:
            padding = int(SAMPLES_PER_TRACK - len(y))
            offset = padding // 2
            y = np.pad(y, (offset, padding - offset), 'constant')

        if librosa is not None:
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        else:
            audio = tf.convert_to_tensor(y, dtype=tf.float32)
            stft = tf.signal.stft(
                audio,
                frame_length=512,
                frame_step=256,
                fft_length=512,
                window_fn=tf.signal.hann_window,
                pad_end=False,
            )
            spectrogram = tf.square(tf.abs(stft))
            mel_matrix = tf.signal.linear_to_mel_weight_matrix(
                num_mel_bins=64,
                num_spectrogram_bins=spectrogram.shape[-1],
                sample_rate=sr,
                lower_edge_hertz=80.0,
                upper_edge_hertz=sr / 2.0,
            )
            log_mel = tf.math.log(tf.matmul(spectrogram, mel_matrix) + 1e-6)
            mfcc = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :N_MFCC].numpy().T
        feature = mfcc.T
        return feature[np.newaxis, ...]

    except Exception as e:
        print(f"Audio Preprocessing Error: {e}")
        return None

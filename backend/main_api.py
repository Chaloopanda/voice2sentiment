import os
import site
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# ======================================================================
# 🚨 WINDOWS GPU DLL FIX (MUST BE AT THE VERY TOP) 🚨
# Forces Windows to find the CUDA libraries hidden inside PyTorch
# ======================================================================
try:
    site_packages = site.getsitepackages()[0]
    torch_lib_path = os.path.join(site_packages, "torch", "lib")
    os.environ["PATH"] = torch_lib_path + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

import io
import shutil
import logging
import secrets
import tempfile
import time
import subprocess
from typing import List
from contextlib import asynccontextmanager
import numpy as np

# --- Third Party Imports ---
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.openapi.docs import get_swagger_ui_html
try:
    from pydub import AudioSegment
except ImportError:  # pragma: no cover - depends on deployment environment
    AudioSegment = None
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

# --- Local Imports ---
import api_config
from emotion_model import EmotionPredictor
from language_model import MultiLanguagePredictor
from audio_text_model import AudioTextPredictor
from fusion_larf import (
    FusionInput,
    LexiconTextEmotionPredictor,
    RLLARFController,
    normalize_probs,
)
from research_config import EMOTION_LABELS, LANGUAGE_LABELS, RESEARCH_ARTIFACTS_DIR

# ======================================================================
# ------------------------- CONFIGURATION ------------------------------
# ======================================================================

load_dotenv()

# --- Security Config ---
DOCS_USERNAME = os.getenv("DOCS_USERNAME", "admin")
DOCS_PASSWORD = os.getenv("DOCS_PASSWORD", "secret123")

# Gemini Configuration
TEXT_MODEL_NAME = "gemini-1.5-flash"

# Load API Keys safely
API_KEYS = [
    os.getenv(f"GEMINI_API_KEY_{i}") for i in range(1, 6)
    if os.getenv(f"GEMINI_API_KEY_{i}")
]

if not API_KEYS and os.getenv("GEMINI_API_KEY"):
    API_KEYS.append(os.getenv("GEMINI_API_KEY"))

if not API_KEYS:
    logging.warning("No Gemini API keys found in .env file.")

MULTI_MODEL_PATHS = {
    'hindi': os.getenv("HINDI_MODEL_PATH"),
    'english': os.getenv("ENGLISH_MODEL_PATH"),
    'bengali': os.getenv("BENGALI_MODEL_PATH")
}

logging.basicConfig(level=logging.INFO)

# ======================================================================
# ------------------------- GLOBAL INSTANCES ---------------------------
# ======================================================================

multi_lang_predictor = None
emotion_predictor = None
audio_text_predictor = None
text_emotion_predictor = None
rl_larf_controller = None

class KeyManager:
    """Manages rotation of Gemini API keys."""
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.current_index = 0

    def get_current_key(self) -> str:
        if not self.keys: return None
        return self.keys[self.current_index]

    def rotate_key(self):
        if not self.keys: return
        prev_index = self.current_index
        self.current_index = (self.current_index + 1) % len(self.keys)
        logging.info(f"Rotating API Key: Switched from #{prev_index+1} to #{self.current_index+1}")

key_manager = KeyManager(API_KEYS)

class TextRequest(BaseModel):
    text: str

# ======================================================================
# --------------------------- STARTUP ----------------------------------
# ======================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global multi_lang_predictor, emotion_predictor, audio_text_predictor, text_emotion_predictor, rl_larf_controller
    
    logging.info("Initializing Audio-to-Text Predictor...")
    audio_text_predictor = AudioTextPredictor()
    
    # Load Emotion Model
    emotion_path = os.getenv("EMOTION_MODEL_PATH")
    emotion_predictor = EmotionPredictor(emotion_path)
        
    # Load Multi-Language Models
    logging.info("Initializing Multi-Language Predictor...")
    try:
        multi_lang_predictor = MultiLanguagePredictor(MULTI_MODEL_PATHS)
    except Exception as e:
        logging.error(f"Failed to load MultiLanguagePredictor: {e}")

    text_emotion_predictor = LexiconTextEmotionPredictor()
    controller_path = os.getenv(
        "RL_LARF_CONTROLLER_PATH",
        str(RESEARCH_ARTIFACTS_DIR / "fusion" / "rl_larf_controller.pkl"),
    )
    if os.path.exists(controller_path):
        try:
            rl_larf_controller = RLLARFController.load(controller_path)
            logging.info(f"Loaded RL-LARF controller from {controller_path}")
        except Exception as e:
            logging.error(f"Failed to load RL-LARF controller: {e}")
            rl_larf_controller = RLLARFController()
    else:
        rl_larf_controller = RLLARFController()
        
    yield  # The application runs here
    # Cleanup logic (if any) goes here

# ======================================================================
# ------------------------- APP SETUP ----------------------------------
# ======================================================================

app = FastAPI(
    title="AI Audio & Text Analysis API",
    description="""Unified API for Emotion Detection, Language ID, and Gemini Voice/Text Services.""",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)
security = HTTPBasic()

# ======================================================================
# ----------------------- HELPER FUNCTIONS -----------------------------
# ======================================================================

def save_as_temp_wav(audio_bytes: bytes, filename: str) -> str:
    """Safely saves bytes to a temporary WAV file to prevent ML library crashes."""
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    temp_path = temp_file.name
    temp_file.close()

    if filename.lower().endswith(".wav"):
        with open(temp_path, "wb") as f:
            f.write(audio_bytes)
        return temp_path
    
    if shutil.which("ffmpeg") is None:
        logging.error("FFmpeg not found. Cannot convert non-WAV audio.")
        os.remove(temp_path)
        return None
        
    try:
        if AudioSegment is None:
            input_suffix = os.path.splitext(filename or "")[1] or ".audio"
            input_file = tempfile.NamedTemporaryFile(delete=False, suffix=input_suffix)
            input_path = input_file.name
            input_file.write(audio_bytes)
            input_file.close()
            try:
                completed = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        input_path,
                        "-ac",
                        "1",
                        "-ar",
                        "22050",
                        "-acodec",
                        "pcm_s16le",
                        temp_path,
                    ],
                    capture_output=True,
                    check=False,
                )
                if completed.returncode != 0:
                    logging.error(
                        f"FFmpeg conversion failed: {completed.stderr.decode('utf-8', errors='ignore')[:240]}"
                    )
                    os.remove(temp_path)
                    return None
                return temp_path
            finally:
                if os.path.exists(input_path):
                    os.remove(input_path)

        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
        audio.export(temp_path, format="wav", codec="pcm_s16le")
        return temp_path
    except Exception as e:
        logging.error(f"Conversion Error: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return None

# ======================================================================
# -------------------------- ROUTES ------------------------------------
# ======================================================================

@app.get("/")
def read_root():
    return {
        "status": "active",
        "docs_url": "/docs",
        "gpu_status": "GPU running Whisper, CPU running TensorFlow",
        "multimodal_endpoint": "/predict_multimodal",
        "Build by": "Aditya Choudhary"
    }

# --- Local Model Endpoints ---

@app.post("/predict_emotion")
async def predict_emotion(audio_file: UploadFile = File(...)):
    if emotion_predictor is None or emotion_predictor.model is None:
        raise HTTPException(status_code=503, detail="Emotion model not loaded.")

    audio_bytes = await audio_file.read()
    temp_path = save_as_temp_wav(audio_bytes, audio_file.filename)
    
    if not temp_path:
        raise HTTPException(status_code=400, detail="Invalid audio format or FFmpeg missing.")

    try:
        emotion, confidence, pred_time = emotion_predictor.predict(temp_path)
        if emotion is None:
            raise HTTPException(status_code=400, detail="Processing failed.")

        return {
            "emotion": emotion,
            "confidence": f"{confidence * 100:.2f}%",
            "prediction_time": f"{pred_time} seconds"
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/M_predict_language")
async def predict_language_multi(audio_file: UploadFile = File(...)):
    if not multi_lang_predictor:
        raise HTTPException(status_code=503, detail="Predictor not ready.")

    audio_bytes = await audio_file.read()
    temp_path = save_as_temp_wav(audio_bytes, audio_file.filename)
    
    if not temp_path:
        raise HTTPException(status_code=400, detail="Invalid audio format or FFmpeg missing.")

    try:
        result, pred_time = multi_lang_predictor.predict(temp_path)
        return {
            "predicted_language": result,
            "prediction_time": f"{pred_time} seconds"
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/predict_text")
async def predict_text(audio_file: UploadFile = File(...)):
    if not audio_text_predictor or not audio_text_predictor.model:
        raise HTTPException(status_code=503, detail="Text model not loaded.")

    audio_bytes = await audio_file.read()
    temp_path = save_as_temp_wav(audio_bytes, audio_file.filename)
    
    if not temp_path:
        raise HTTPException(status_code=400, detail="Invalid audio format or FFmpeg missing.")

    try:
        text, pred_time, detected_lang, prob = audio_text_predictor.predict(temp_path)
        return {
            "transcribed_text": text,
            "detected_language": detected_lang,
            "language_probability": f"{prob * 100:.2f}%",
            "prediction_time": f"{pred_time} seconds"
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/predict_multimodal")
async def predict_multimodal(audio_file: UploadFile = File(...)):
    """RL-LARF multimodal prediction endpoint.

    Uses existing acoustic/language/ASR models and a local text branch. If no
    trained RL-LARF controller artifact exists, the controller defaults to a
    deterministic confidence-fusion policy.
    """
    if emotion_predictor is None or emotion_predictor.model is None:
        raise HTTPException(status_code=503, detail="Emotion model not loaded.")
    if not audio_text_predictor or not audio_text_predictor.model:
        raise HTTPException(status_code=503, detail="Text model not loaded.")
    if text_emotion_predictor is None or rl_larf_controller is None:
        raise HTTPException(status_code=503, detail="Fusion components not ready.")

    started = time.time()
    audio_bytes = await audio_file.read()
    temp_path = save_as_temp_wav(audio_bytes, audio_file.filename)

    if not temp_path:
        raise HTTPException(status_code=400, detail="Invalid audio format or FFmpeg missing.")

    try:
        emotion_probs_dict = emotion_predictor.predict_proba(temp_path)
        if not emotion_probs_dict:
            raise HTTPException(status_code=400, detail="Emotion processing failed.")
        audio_probs = np.array(
            [emotion_probs_dict.get(label, 0.0) for label in EMOTION_LABELS],
            dtype=float,
        )
        audio_probs = normalize_probs(audio_probs)

        if multi_lang_predictor:
            language_probs_dict = multi_lang_predictor.predict_proba(temp_path) or {}
        else:
            language_probs_dict = {}

        transcript, text_time, detected_lang, asr_prob = audio_text_predictor.predict(temp_path)
        sentiment, text_probs, text_conf = text_emotion_predictor.predict(transcript)

        language_probs = np.array(
            [language_probs_dict.get(label, 0.0) for label in LANGUAGE_LABELS],
            dtype=float,
        )
        if language_probs.sum() <= 1e-9 and detected_lang in LANGUAGE_LABELS:
            language_probs = np.full(len(LANGUAGE_LABELS), 0.05, dtype=float)
            language_probs[LANGUAGE_LABELS.index(detected_lang)] = 0.90
        language_probs = normalize_probs(language_probs)

        fusion_input = FusionInput(
            audio_probs=audio_probs,
            text_probs=text_probs,
            language_probs=language_probs,
            asr_confidence=float(asr_prob or 0.0),
            duration=3.0,
        )
        fusion_result = rl_larf_controller.predict(fusion_input)
        fused_probs = fusion_result["probs"]
        predicted_index = int(np.argmax(fused_probs))
        predicted_emotion = EMOTION_LABELS[predicted_index]

        return {
            "emotion": predicted_emotion,
            "sentiment": sentiment,
            "language": detected_lang,
            "transcript": transcript,
            "confidence": f"{float(np.max(fused_probs)) * 100:.2f}%",
            "reliability": f"{fusion_result['reliability'] * 100:.2f}%",
            "fusion_action": fusion_result["action"],
            "fusion_weights": fusion_result["weights"],
            "audio_emotion_probs": {
                label: float(audio_probs[index]) for index, label in enumerate(EMOTION_LABELS)
            },
            "text_emotion_probs": {
                label: float(text_probs[index]) for index, label in enumerate(EMOTION_LABELS)
            },
            "language_probs": {
                label: float(language_probs[index]) for index, label in enumerate(LANGUAGE_LABELS)
            },
            "asr_language_probability": f"{float(asr_prob or 0.0) * 100:.2f}%",
            "prediction_time": f"{round(time.time() - started, 4)} seconds",
            "text_prediction_time": f"{text_time} seconds",
            "low_reliability": fusion_result["action"] == "abstain_low_reliability",
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# --- Gemini Endpoints ---

@app.post("/refine-text")
async def refine_text(request: TextRequest):
    """Refine text using Gemini with Key Rotation."""
    system_instruction = """
    Analyze the user's input text.
    - If educational: Format nicely, add headers, summarize.
    - If casual: Fix grammar/spelling only. Return refined text.
    """

    attempts = 0
    max_attempts = len(key_manager.keys) if key_manager.keys else 1
    
    while attempts < max_attempts:
        current_key = key_manager.get_current_key()
        if not current_key: break
        
        try:
            client = genai.Client(api_key=current_key)
            response = await client.aio.models.generate_content(
                model=TEXT_MODEL_NAME,
                contents=request.text,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3
                )
            )
            return {"processed_text": response.text if response.text else "No content."}

        except Exception as e:
            logging.warning(f"Key failure: {e}")
            key_manager.rotate_key()
            attempts += 1
            
    raise HTTPException(status_code=500, detail="All API keys failed.")

# --- Security/Docs Endpoints ---
def get_current_username(credentials: HTTPBasicCredentials = Depends(security)):
    if not (secrets.compare_digest(credentials.username, DOCS_USERNAME) and 
            secrets.compare_digest(credentials.password, DOCS_PASSWORD)):
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Basic"})
    return credentials.username

@app.get("/docs", include_in_schema=False)
async def get_docs(username: str = Depends(get_current_username)):
    return get_swagger_ui_html(openapi_url="/openapi.json", title="Docs")

@app.get("/openapi.json", include_in_schema=False)
async def get_openapi(username: str = Depends(get_current_username)):
    return app.openapi()

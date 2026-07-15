import os
import time
import numpy as np
import tensorflow as tf
from api_config import preprocess_audio

# --- Emotion Mapping ---
EMOTIONS = {
    0: 'angry', 1: 'disgust', 2: 'fear', 
    3: 'happy', 4: 'neutral', 5: 'sad'
}

class EmotionPredictor:
    """Handles loading and inference for the Emotion Detection model."""
    
    def __init__(self, model_path):
        self.model = None
        self._load_model(model_path)

    def _load_model(self, path):
        print("--- Loading Emotion Model (CPU Optimized) ---")
        if path and os.path.exists(path):
            try:
                self.model = tf.keras.models.load_model(path, compile=False)
                print("Emotion model loaded")
            except Exception as e:
                print(f"Error loading emotion model: {e}")
        else:
            print("Emotion model path invalid or missing")
        print("-" * 35)

    def predict(self, audio_input):
        """Runs audio through the emotion model."""
        start_time = time.time() # Start timer
        
        if self.model is None:
            return None, 0.0, 0.0
            
        probabilities = self.predict_proba(audio_input)
        if probabilities is None:
            return None, 0.0, 0.0

        predicted_emotion = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted_emotion]
        prediction_time = round(time.time() - start_time, 4) # Stop timer
        
        return predicted_emotion, confidence, prediction_time

    def predict_proba(self, audio_input):
        """Returns a full emotion probability dictionary for fusion research."""
        if self.model is None:
            return None

        features = preprocess_audio(audio_input)
        if features is None:
            return None

        predictions = self.model.predict(features, verbose=0)[0]
        return {
            EMOTIONS.get(index, f"class_{index}"): float(probability)
            for index, probability in enumerate(predictions)
        }

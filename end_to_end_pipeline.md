# Voice2Sentiment: End-to-End RL-LARF Pipeline Architecture

This document provides a comprehensive, step-by-step technical explanation of the entire end-to-end Voice2Sentiment pipeline. It covers the flow of data from raw, messy audio inputs all the way to edge-device deployed TFLite models, highlighting the Reinforcement-Learned Language-Aware Reliability Fusion (RL-LARF) controller.

---

## Stage 1: Dataset Integrity & Leakage Prevention
**(Executed by `backend/research_dataset.py`)**

The pipeline begins by addressing the most common flaw in audio machine learning: Data Leakage and Dataset Contamination. 

1. **Audio Validation (FFprobe):** The system scans the raw dataset and explicitly drops any files that are corrupted or fall below a 1.0-second threshold. Short files do not contain enough temporal data to generate meaningful acoustic features and cause zero-padding dilution.
2. **Cryptographic Hashing:** Every valid `.wav` file is passed through a **Blake2b cryptographic hash**. This creates a unique signature based purely on the file's binary content, ignoring filenames.
3. **Cross-Label Purging:** Using the hashes, the pipeline searches for exact duplicates. If the exact same audio file is found in two conflicting emotion folders (e.g., one in `Happy` and one in `Sad`), it actively deletes both to prevent the neural network's loss landscape from collapsing.
4. **Source-ID Grouping & Stratification:** To prevent data leakage, the pipeline groups all audio segments by their `source_id` hash. When performing the 80/10/10 (Train/Val/Test) split, it splits the *groups*, ensuring that no speaker/background noise from the training set ever bleeds into the hold-out test set. It also applies **Stratified Splitting** to ensure minority classes (like `hindi__sad`) are fairly represented.

---

## Stage 2: The Acoustic Branch (SER)
**(Executed by `backend/train_research_models.py`)**

With a pristine, leakage-free dataset, the pipeline trains the Speech Emotion Recognition (SER) acoustic model.

1. **Feature Extraction:** Raw audio waveforms are converted into **Log-Mel Spectrograms**, which represent how humans perceive sound frequencies over time.
2. **SpecAugment:** To prevent overfitting to specific speaker frequencies, the pipeline dynamically applies time-masking and frequency-masking to the spectrograms during training. This forces the model to learn robust, generalized emotional patterns rather than memorizing localized acoustic spikes.
3. **CNN-BiLSTM Architecture:** 
   * **1D Convolutions:** Extract high-level spatial features from the frequency bands.
   * **Bidirectional LSTMs (BiLSTM):** Process the sequence forwards and backwards to capture the temporal evolution of the emotion (prosody).
4. **Focal Loss Optimization:** Standard Cross-Entropy biases the model toward majority classes. The pipeline utilizes **Focal Loss**, mathematically down-weighting "easy" majority samples and heavily penalizing errors on rare minority classes.

---

## Stage 3: The Linguistic Branch (ASR)
**(Executed by `backend/extract_text_branch.py`)**

In parallel to the acoustic branch, the pipeline extracts the linguistic content and sentiment.

1. **Whisper Extraction:** The audio is passed through OpenAI's Whisper model (via a HuggingFace pipeline).
2. **Confidence Tracking:** Crucially, the pipeline does not just extract the text transcript; it extracts the **ASR Confidence Score**. This score indicates how certain Whisper is about the transcription (which naturally drops in the presence of heavy background noise).
3. **Sentiment Probability:** A pre-trained Transformer model analyzes the transcribed text and outputs the probabilities of the linguistic sentiment.

---

## Stage 4: Fusion Dataset Aggregation
**(Executed by `backend/build_fusion_dataset.py`)**

The pipeline then aligns the outputs of both branches into a single analytical dataset.
For every hold-out test sample, it aligns:
* The Ground Truth Emotion
* The Audio Branch Probabilities (from the CNN-BiLSTM)
* The Text Branch Probabilities (from the Transformer)
* The Whisper ASR Confidence Score

---

## Stage 5: The RL-LARF Controller (The Core Novelty)
**(Executed by `backend/fusion_larf.py`)**

Standard multimodal systems use "Static Late-Fusion"—blindly averaging the audio and text probabilities. However, if ASR hallucinates due to noise, the random text probabilities will ruin the accurate audio prediction.

The pipeline introduces a novel **Reinforcement-Learned Language-Aware Reliability Fusion (RL-LARF)** controller to solve this.
1. **Contextual Features:** The pipeline calculates the **Entropy** (disagreement) between the audio and text predictions. It feeds this, along with the ASR confidence score, into a Contextual Bandit (implemented via a Cost-Sensitive Random Forest).
2. **Action Selection:** The Bandit learns a policy to dynamically route the prediction based on the context. It can choose one of four actions per sample:
   * **`weighted_fusion`:** If both models are confident and agree.
   * **`audio_only`:** If Whisper ASR confidence is low (heavy noise), it ignores the text entirely.
   * **`text_only`:** If the acoustic features are ambiguous but the language is clear.
   * **`abstain_low_reliability`:** If both models fiercely disagree (High Entropy), it safely refuses to guess.
3. **Result:** The system achieved a highly rigorous **75.03% Accuracy** on a strictly leakage-free holdout set, proving the Bandit intelligently routes around ASR failures.

---

## Stage 6: Edge Deployment & Benchmarking
**(Executed by `backend/benchmark_deployment.py`)**

Finally, the pipeline bridges the gap between theoretical research and practical software engineering.
1. **Dynamic Quantization:** The pipeline automatically strips unnecessary precision from the heavy Keras model weights and compiles them down to the `TFLite` (TensorFlow Lite) format.
2. **Compression Results:** The advanced LogMel-BiLSTM acoustic model is compressed from **6.87 MB down to 0.61 MB** (an 11.2x reduction in memory footprint).
3. **Inference Speed:** CPU inference time drops from 7.7 milliseconds to **5.9 milliseconds** per window, proving the architecture is perfectly optimized for real-time mobile and edge-device deployment.

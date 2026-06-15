# Speech Emotion Recognition System

## Overview

The Speech Emotion Recognition System is a Deep Learning-based application that identifies human emotions from speech audio signals. The project combines Audio Signal Processing, Feature Extraction, Machine Learning, and an interactive Streamlit dashboard to analyze speech and classify emotions.

The system extracts meaningful audio features from speech recordings and predicts the speaker's emotional state using a trained neural network model.


## Features

* Speech Emotion Classification
* Audio Feature Extraction using Librosa
* Deep Neural Network-based Prediction
* Emotion Confidence Score
* Top 3 Emotion Predictions
* Audio Waveform Visualization
* Spectrogram Visualization
* MFCC Heatmap Visualization
* Prediction History Tracking
* Downloadable Prediction Report
* Interactive Streamlit Dashboard



## Supported Emotions

* Angry
* Calm
* Disgust
* Fearful
* Happy
* Neutral
* Sad
* Surprised



## Datasets Used

### RAVDESS Dataset

Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)

### CREMA-D Dataset

Crowd-sourced Emotional Multimodal Actors Dataset (CREMA-D)



## Technologies Used

* Python
* TensorFlow / Keras
* Librosa
* NumPy
* Pandas
* Scikit-Learn
* Matplotlib
* Streamlit


## Audio Features Extracted

The system extracts multiple audio features:

* MFCC (Mel Frequency Cepstral Coefficients)
* Chroma Features
* Mel Spectrogram Features

These features are used as input to the Deep Neural Network model.



## Model Architecture

The final model uses:

* Dense Neural Network
* Batch Normalization
* Dropout Regularization
* Early Stopping
* Learning Rate Scheduling



## Experiments Conducted

* RAVDESS Dataset Training
* CNN-Based Emotion Recognition
* Multi-Dataset Training (RAVDESS + CREMA-D)
* Feature Engineering using MFCC, Chroma, and Mel Spectrograms
* Audio Signal Processing using Librosa


## Results

* Deep Neural Network Model trained on speech emotion datasets
* Interactive Streamlit application for real-time predictions
* Visual analytics including waveform, spectrogram, and MFCC heatmaps



## Installation

### Clone Repository

```bash
git clone https://github.com/manas2385/Algonive_Speech_Emotion_Recognition_System.git
cd Algonive_Speech_Emotion_Recognition_System
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## Future Improvements

* Real-time microphone input
* Advanced CNN/LSTM architectures
* Transfer Learning using Wav2Vec2
* Improved multi-dataset training
* Cloud Deployment




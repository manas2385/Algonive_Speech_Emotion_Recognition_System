import numpy as np
import librosa
import tensorflow as tf

model = tf.keras.models.load_model(
    "models/emotion_model.keras"
)

classes = np.load(
    "models/emotion_classes.npy",
    allow_pickle=True
)

def extract_features(file_path):

    import soundfile as sf

    audio, sample_rate = sf.read(file_path)

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    audio = audio.astype("float32")

    mfcc = np.mean(
        librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        ).T,
        axis=0
    )

    chroma = np.mean(
        librosa.feature.chroma_stft(
            y=audio,
            sr=sample_rate
        ).T,
        axis=0
    )

    mel = np.mean(
        librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate
        ).T,
        axis=0
    )

    features = np.hstack([
        mfcc,
        chroma,
        mel
    ])

    return features


def predict_emotion(file_path):

    features = extract_features(file_path)

    features = features.reshape(1, -1)

    prediction = model.predict(
        features,
        verbose=0
    )[0]

    emotion = classes[np.argmax(prediction)]

    confidence = np.max(prediction)

    return emotion, confidence, prediction
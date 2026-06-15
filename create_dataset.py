import os
import librosa
import numpy as np

RAVDESS_PATH = "datasets/RAVDESS"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

X = []
y = []

for actor in os.listdir(RAVDESS_PATH):

    actor_path = os.path.join(RAVDESS_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if file.endswith(".wav"):

            file_path = os.path.join(actor_path, file)

            emotion_code = file.split("-")[2]
            emotion = emotion_map[emotion_code]

            audio, sr = librosa.load(
                file_path,
                duration=3,
                offset=0.5
            )

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=40
            )

            # Fixed size
            if mfcc.shape[1] < 173:
                pad_width = 173 - mfcc.shape[1]
                mfcc = np.pad(
                    mfcc,
                    pad_width=((0, 0), (0, pad_width)),
                    mode='constant'
                )
            else:
                mfcc = mfcc[:, :173]

            X.append(mfcc)
            y.append(emotion)

X = np.array(X)
y = np.array(y)

os.makedirs("processed_data", exist_ok=True)

np.save("processed_data/X.npy", X)
np.save("processed_data/y.npy", y)

print("Dataset saved")
print("X shape:", X.shape)
print("y shape:", y.shape)
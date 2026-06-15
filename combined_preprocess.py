import os
import numpy as np
import pandas as pd
from feature_extraction import extract_features

data = []

# -------------------------
# RAVDESS
# -------------------------

ravdess_path = "datasets/RAVDESS"

ravdess_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust"
}

print("Processing RAVDESS...")

for actor in os.listdir(ravdess_path):

    actor_path = os.path.join(ravdess_path, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if not file.endswith(".wav"):
            continue

        emotion_code = file.split("-")[2]

        if emotion_code not in ravdess_map:
            continue

        emotion = ravdess_map[emotion_code]

        file_path = os.path.join(actor_path, file)

        features = extract_features(file_path)

        if features is not None:

            row = list(features)
            row.append(emotion)

            data.append(row)

# -------------------------
# CREMA-D
# -------------------------

crema_path = "datasets/AudioWAV"

crema_map = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}

print("Processing CREMA-D...")

for file in os.listdir(crema_path):

    if not file.endswith(".wav"):
        continue

    parts = file.split("_")

    emotion_code = parts[2]

    if emotion_code not in crema_map:
        continue

    emotion = crema_map[emotion_code]

    file_path = os.path.join(crema_path, file)

    features = extract_features(file_path)

    if features is not None:

        row = list(features)
        row.append(emotion)

        data.append(row)

# -------------------------
# DataFrame
# -------------------------

columns = []

for i in range(40):
    columns.append(f"mfcc_{i}")

for i in range(12):
    columns.append(f"chroma_{i}")

for i in range(128):
    columns.append(f"mel_{i}")

columns.append("emotion")

df = pd.DataFrame(
    data,
    columns=columns
)

os.makedirs(
    "processed_data",
    exist_ok=True
)

df.to_csv(
    "processed_data/combined_emotion_features.csv",
    index=False
)

print("\nDone")
print("Shape:", df.shape)
print(df["emotion"].value_counts())
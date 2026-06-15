import os
import pandas as pd
from feature_extraction import extract_features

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

data = []

for actor in os.listdir(RAVDESS_PATH):

    actor_path = os.path.join(RAVDESS_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if file.endswith(".wav"):

            emotion_code = file.split("-")[2]

            emotion = emotion_map[emotion_code]

            file_path = os.path.join(actor_path, file)

            features = extract_features(file_path)

            if features is not None:

                row = list(features)
                row.append(emotion)

                data.append(row)

columns = []

for i in range(40):
    columns.append(f"mfcc_{i}")

for i in range(12):
    columns.append(f"chroma_{i}")

for i in range(128):
    columns.append(f"mel_{i}")

columns.append("emotion")

df = pd.DataFrame(data, columns=columns)

os.makedirs("processed_data", exist_ok=True)
df.to_csv(
    "processed_data/emotion_features.csv",
    index=False
)
print("Dataset created successfully")
print(df.head())
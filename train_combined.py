import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    BatchNormalization,
    Input
)

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)



df = pd.read_csv(
    "processed_data/combined_emotion_features.csv"
)

X = df.drop("emotion", axis=1).values
y = df["emotion"].values



encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

classes = encoder.classes_

print("\nClasses:")
print(classes)

y_categorical = to_categorical(y_encoded)



scaler = StandardScaler()
X = scaler.fit_transform(X)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape :", X_test.shape)



model = Sequential([

    Input(shape=(X.shape[1],)),

    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(len(classes), activation='softmax')
])



model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)



early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6
)



history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=64,
    callbacks=[
        early_stop,
        reduce_lr
    ]
)



loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(f"\nFinal Accuracy: {accuracy:.4f}")



y_pred = model.predict(X_test)

y_pred_classes = np.argmax(
    y_pred,
    axis=1
)

y_true_classes = np.argmax(
    y_test,
    axis=1
)

print(
    classification_report(
        y_true_classes,
        y_pred_classes,
        target_names=classes
    )
)



model.save(
    "models/emotion_model_combined.keras"
)

np.save(
    "models/emotion_classes_combined.npy",
    classes
)

print("\nCombined model saved.")
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Flatten,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

# Load dataset
X = np.load("processed_data/X.npy")
y = np.load("processed_data/y.npy")

# Add channel dimension
X = X[..., np.newaxis]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

classes = encoder.classes_

print("\nClasses:")
print(classes)

# One-hot encoding
y_categorical = to_categorical(y_encoded)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape :", X_test.shape)

# CNN Model
model = Sequential([

    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(40,173,1)
    ),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Conv2D(
        128,
        (3,3),
        activation='relu'
    ),
    BatchNormalization(),
    MaxPooling2D((2,2)),

    Flatten(),

    Dense(
        256,
        activation='relu'
    ),
    Dropout(0.4),

    Dense(
        128,
        activation='relu'
    ),
    Dropout(0.3),

    Dense(
        len(classes),
        activation='softmax'
    )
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
    epochs=50,
    batch_size=32,
    callbacks=[early_stop, reduce_lr]
)

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(f"\nFinal Accuracy: {accuracy:.4f}")

# Save model
model.save(
    "models/emotion_cnn.keras"
)

np.save(
    "models/emotion_classes.npy",
    classes
)

print("\nCNN model saved successfully")
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# ----------------------------
# Configuration
# ----------------------------
data_dir = "data"
test_dir = "test_data"
img_size = 64
use_grayscale = True
class_names = ['A','B','C','D','E']

# ----------------------------
# Load and preprocess training data
# ----------------------------
images = []
labels = []

for folder in class_names:
    folder_path = os.path.join(data_dir, folder)

    if not os.path.isdir(folder_path):
        print(f"Warning: folder {folder_path} not found.")
        continue

    label = class_names.index(folder)

    for file_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        if use_grayscale:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = cv2.resize(img, (img_size, img_size))
        img = img / 255.0

        images.append(img)
        labels.append(label)

images = np.array(images)
labels = np.array(labels)

if use_grayscale:
    images = np.expand_dims(images, axis=-1)

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

# ----------------------------
# Train/validation split
# ----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Validation samples:", X_val.shape[0])

# ----------------------------
# CNN Model
# ----------------------------
model = models.Sequential()

model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=images.shape[1:]))
model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Conv2D(128, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))

model.add(layers.Flatten())

model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dropout(0.5))

model.add(layers.Dense(len(class_names), activation='softmax'))

model.summary()

# ----------------------------
# Compile model
# ----------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# Train model
# ----------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=25,
    batch_size=32,
    validation_data=(X_val, y_val)
)

# ----------------------------
# Final evaluation
# ----------------------------
loss, accuracy = model.evaluate(X_val, y_val)

print("\n==============================")
print(f"Final Validation Accuracy: {accuracy*100:.2f}%")
print("==============================")

# ----------------------------
# Save model
# ----------------------------
model.save("asl_model.h5")
print("Model saved as asl_model.h5!")

# =====================================================
# TEST IMAGES FROM test_data FOLDER
# =====================================================

print("\nRunning predictions on test_data...\n")

for file_name in os.listdir(test_dir):

    img_path = os.path.join(test_dir, file_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    # ----------------------------
    # Crop center region (simulate webcam box)
    # ----------------------------
    h, w, _ = img.shape

    x1 = int(w * 0.25)
    x2 = int(w * 0.75)
    y1 = int(h * 0.25)
    y2 = int(h * 0.75)

    roi = img[y1:y2, x1:x2]

    # ----------------------------
    # Same preprocessing as webcam
    # ----------------------------
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (img_size, img_size))
    normalized = resized / 255.0

    input_data = np.expand_dims(normalized, axis=(0, -1))

    # ----------------------------
    # Predict
    # ----------------------------
    prediction = model.predict(input_data, verbose=0)

    class_idx = np.argmax(prediction)
    confidence = np.max(prediction)

    letter = class_names[class_idx]

    print(f"{file_name} -> Prediction: {letter} ({confidence*100:.2f}% confidence)")

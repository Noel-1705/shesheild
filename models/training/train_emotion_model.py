import os
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- 1. CONFIGURATION & PATHS ---
DATASET_PATH = 'datasets/TESS/'  # Adjust based on your exact folder location
MODEL_SAVE_PATH = 'models/trained/emotion_model.h5'
# TESS folders: OAF_Fear, OAF_neutral, etc.
TARGET_EMOTIONS = ['fear', 'neutral', 'angry', 'sad', 'happy'] 

# --- 2. FEATURE EXTRACTION FUNCTION ---
def extract_mfcc(file_path):
    """
    Extracts 40 MFCCs from an audio file and pads/trims to 3 seconds.
    """
    try:
        # Load audio (3 seconds max)
        y, sr = librosa.load(file_path, duration=3.0, sr=22050)
        
        # Ensure consistent length (padding if too short)
        if len(y) < 66150:
            y = np.pad(y, (0, 66150 - len(y)))
            
        # Extract MFCCs (40 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        # Average over time to get a fixed feature vector
        mfccs_processed = np.mean(mfccs.T, axis=0)
        
        return mfccs_processed
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# --- 3. DATA LOADING LOOP ---
X = []
y = []

print("⏳ Starting Feature Extraction Loop...")
for folder in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder)
    if os.path.isdir(folder_path):
        # Determine emotion from folder name (TESS uses OAF_emotion_name)
        emotion = folder.split('_')[-1].lower()
        
        if emotion in TARGET_EMOTIONS:
            print(f"Processing folder: {folder}")
            for file in os.listdir(folder_path):
                if file.endswith('.wav'):
                    file_path = os.path.join(folder_path, file)
                    features = extract_mfcc(file_path)
                    if features is not None:
                        X.append(features)
                        y.append(emotion)

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

# Encode labels (e.g., 'fear' -> 0, 'happy' -> 1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data: 70% Train, 30% Test
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

# --- 4. BUILD CNN-LSTM MODEL ---
# Reshape for CNN (Samples, Features, 1)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

def build_model(input_shape):
    model = models.Sequential([
        # CNN layers for spatial feature detection
        layers.Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        layers.Conv1D(128, kernel_size=3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        
        # LSTM for temporal (time-based) patterns
        layers.LSTM(64, return_sequences=True),
        layers.LSTM(32),
        
        # Dense layers for final classification
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(TARGET_EMOTIONS), activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_model((40, 1))
model.summary()

# --- 5. TRAINING ---
print("🚀 Training starting...")
model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test))

# --- 6. SAVE MODEL ---
os.makedirs('../trained', exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"✅ SUCCESS: Model saved to {MODEL_SAVE_PATH}")
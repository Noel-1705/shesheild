import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import os

class EmotionRecognitionTrainer:
    def __init__(self, dataset_paths, target_emotions=['fearful', 'neutral', 'angry', 'sad', 'happy']):
        self.dataset_paths = dataset_paths
        self.target_emotions = target_emotions
        self.label_encoder = LabelEncoder()
        
    def prepare_data(self):
        """Load and preprocess all datasets"""
        X, y = [], []
        
        for dataset_path in self.dataset_paths:
            # Process RAVDESS
            if 'RAVDESS' in dataset_path:
                X_temp, y_temp = self.process_ravdess(dataset_path)
                X.extend(X_temp)
                y.extend(y_temp)
            
            # Process CREMA-D
            elif 'CREMA-D' in dataset_path:
                X_temp, y_temp = self.process_cremad(dataset_path)
                X.extend(X_temp)
                y.extend(y_temp)
            
            # Process TESS
            elif 'TESS' in dataset_path:
                X_temp, y_temp = self.process_tess(dataset_path)
                X.extend(X_temp)
                y.extend(y_temp)
        
        # Convert to numpy arrays
        X = np.array(X)
        y = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def process_ravdess(self, path):
        """Process RAVDESS dataset"""
        X, y = [], []
        for actor_folder in os.listdir(path):
            actor_path = os.path.join(path, actor_folder)
            if os.path.isdir(actor_path):
                for file in os.listdir(actor_path):
                    if file.endswith('.wav'):
                        # RAVDESS naming: 03-01-06-01-02-01-12.wav
                        # Emotion is 3rd position: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
                        emotion_code = file.split('-')[2]
                        emotion_map = {'01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'}
                        emotion = emotion_map.get(emotion_code)
                        
                        if emotion in self.target_emotions:
                            features = extract_features(os.path.join(actor_path, file))
                            X.append(features)
                            y.append(emotion)
        return X, y
    
    def train_model(self, model, train_data, val_data, epochs=50):
        """Train the emotion recognition model"""
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Callbacks
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7
        )
        
        # Compile
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, reduce_lr]
        )
        
        return model, history
    
    def evaluate(self, model, test_data):
        """Evaluate model performance"""
        X_test, y_test = test_data
        
        # Overall accuracy
        loss, accuracy = model.evaluate(X_test, y_test)
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        
        # Confusion matrix
        y_pred = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        from sklearn.metrics import classification_report, confusion_matrix
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_classes, 
                                   target_names=self.label_encoder.classes_))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred_classes))
        
        return accuracy

# Usage
trainer = EmotionRecognitionTrainer(
    dataset_paths=['path/to/RAVDESS', 'path/to/CREMA-D', 'path/to/TESS'],
    target_emotions=['fearful', 'neutral', 'angry', 'sad', 'happy']
)

train_data, val_data, test_data = trainer.prepare_data()
model = build_cnn_lstm_model()
trained_model, history = trainer.train_model(model, train_data, val_data)
accuracy = trainer.evaluate(trained_model, test_data)
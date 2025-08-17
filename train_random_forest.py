import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from violence_detector import ViolenceDetection
from face_emotion_extractor import get_emotion_features

# Initialisez les modèles
violence_model = ViolenceDetection()  # Charge ResNet pour violence


def extract_features_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    violence_probs = []
    emotion_features_list = []
    frame_count = 0
    while cap.isOpened() and frame_count < 100:  # Limite à 100 frames par vidéo pour efficacité
        ret, frame = cap.read()
        if not ret:
            break
        # Violence feature
        v_prob = violence_model.process_frame(frame)
        if v_prob is not None:
            violence_probs.append(v_prob)
        # Emotion features
        e_features = get_emotion_features(frame)
        emotion_features_list.append(list(e_features.values()))
        frame_count += 1
    cap.release()
    if len(violence_probs) == 0:
        return None
    # Agrégation : moyenne des probs
    avg_violence = np.mean(violence_probs)
    avg_emotions = np.mean(emotion_features_list, axis=0)
    features = np.concatenate(([avg_violence], avg_emotions))
    return features

# Chargez le dataset
data_dir = 'dataset'  # Remplacez par votre chemin dataset
X = []
y = []
for label, subdir in enumerate(['non_violence', 'violence']):
    path = os.path.join(data_dir, subdir)
    for video in os.listdir(path):
        video_path = os.path.join(path, video)
        features = extract_features_from_video(video_path)
        if features is not None:
            X.append(features)
            y.append(label)  # 0: non_violence, 1: violence

X = np.array(X)
y = np.array(y)

# Split et train Random Forest
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Évaluation
y_pred = rf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

# Sauvegarde du modèle RF
import joblib
joblib.dump(rf, 'random_forest_violence.pkl')
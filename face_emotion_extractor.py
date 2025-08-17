import torch
import cv2
from emotion.emotion import init as init_emotion, detect_emotion  # Import depuis le dossier emotion
# Assume YOLO model pour faces est chargé ; adaptez avec le code du repo
model_yolo = torch.hub.load('ultralytics/yolov5', 'custom', path='emotion/weights/best.pt', force_reload=True)  # Assume le poids YOLO face est best.pt
model_yolo.to('cpu')
init_emotion('cpu')

def get_emotion_features(frame):
    # Détecte les visages avec YOLO
    results = model_yolo(frame)
    emotion_probs = {'anger': 0, 'contempt': 0, 'disgust': 0, 'fear': 0, 'happy': 0, 'neutral': 0, 'sad': 0, 'surprise': 0}
    num_faces = 0
    for det in results.xyxy[0]:
        if det[4] > 0.5:  # Conf > 0.5
            x1, y1, x2, y2 = map(int, det[:4])
            face_crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            emotion_results = detect_emotion([face_crop])
            for label, prob in emotion_results:
                emotion_probs[label] += prob
            num_faces += 1
    if num_faces > 0:
        for k in emotion_probs:
            emotion_probs[k] /= num_faces
    return emotion_probs
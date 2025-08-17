import torch
import torch.nn as nn
import torchvision.transforms as T
import cv2
from collections import deque
from torchvision.models import resnet152
import os

class ViolenceDetection:
    def __init__(self):
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
        ])

        self.device = torch.device('cpu')  # Force CPU
        print(f"[INFO] Utilisation du dispositif : {self.device}")

        self.frame_buffer = deque(maxlen=1)

        try:
            print("[INFO] Chargement du modèle de détection de violence...")
            model_path = os.path.join("models", "violence2_detection_resnet152.pth")

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"[ERREUR] Fichier modèle introuvable : {model_path}")

            self.model = resnet152(pretrained=False)
            self.model.fc = nn.Linear(self.model.fc.in_features, 2)

            checkpoint = torch.load(model_path, map_location=self.device)
            state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
            self.model.load_state_dict(state_dict)

            self.model.to(self.device)
            self.model.eval()
            print("[INFO] Modèle chargé avec succès.")
        except Exception as e:
            print(f"[ERREUR] Échec du chargement du modèle : {e}")
            raise

    def process_frame(self, frame):
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = self.transform(rgb)
            self.frame_buffer.append(tensor)

            if len(self.frame_buffer) == 1:
                input_tensor = torch.stack(list(self.frame_buffer)).to(self.device)
                with torch.no_grad():
                    logits = self.model(input_tensor)
                    probs = torch.softmax(logits, dim=1)
                    violence_prob = probs[0, 1].item()
                    return violence_prob
        except Exception as e:
            print(f"[ERREUR] Erreur de traitement : {e}")
            return None

        return None
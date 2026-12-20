# model_loader.py

import os

from ultralytics import YOLO

# modelul folosit de aplicatie, langa program (inclus si in executabil); daca lipseste, se descarca automat
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo26s.pt")


def load_yolo_model(model_path=MODEL_PATH):
    """Incarca modelul YOLO pre-antrenat pe setul de date COCO."""
    model = YOLO(model_path)
    return model

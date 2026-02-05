import os
from PIL import Image
import io
import pandas as pd
import numpy as np
import time
from typing import Optional, Dict

from ultralytics import YOLO
from ultralytics.yolo.utils.plotting import Annotator, colors

class ModelManager:
    def __init__(self):
        self.models: Dict[str, YOLO] = {}
        self.default_model_name = "yolov8n"
        self._load_initial_models()

    def _load_initial_models(self):
        # Scan models directory for .pt files
        models_dir = "./models"
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
            
        # Hardcoded default path from original code as fallback
        default_path = "./models/sample_model/yolov8n.pt"
        if os.path.exists(default_path):
            self.models["yolov8n"] = YOLO(default_path)
            self.default_model_name = "yolov8n"
        
        # Also look for any other .pt files in organized subdirs or root
        for root, dirs, files in os.walk(models_dir):
            for file in files:
                if file.endswith(".pt"):
                    model_name = os.path.splitext(file)[0]
                    if model_name not in self.models:
                        self.models[model_name] = YOLO(os.path.join(root, file))

    def get_model(self, name: Optional[str] = None) -> YOLO:
        if not name or name not in self.models:
            return self.models.get(self.default_model_name)
        return self.models[name]

    def list_models(self):
        return list(self.models.keys())

# Global Model Manager instance
manager = ModelManager()

def get_image_from_bytes(binary_image: bytes) -> Image:
    """Convert image from bytes to PIL RGB format"""
    return Image.open(io.BytesIO(binary_image)).convert("RGB")

def get_bytes_from_image(image: Image) -> bytes:
    """Convert PIL image to Bytes"""
    return_image = io.BytesIO()
    image.save(return_image, format='JPEG', quality=85)
    return_image.seek(0)
    return return_image

def transform_predict_to_df(results: list, labeles_dict: dict) -> pd.DataFrame:
    """Transform predict from yolov8 to pandas DataFrame."""
    predict_bbox = pd.DataFrame(results[0].to("cpu").numpy().boxes.xyxy, columns=['xmin', 'ymin', 'xmax','ymax'])
    predict_bbox['confidence'] = results[0].to("cpu").numpy().boxes.conf
    predict_bbox['class'] = (results[0].to("cpu").numpy().boxes.cls).astype(int)
    predict_bbox['name'] = predict_bbox["class"].replace(labeles_dict)
    return predict_bbox

def get_model_predict(model: YOLO, input_image: Image, save: bool = False, image_size: int = 640, conf: float = 0.5, augment: bool = False) -> Dict:
    """Get predictions with performance timing."""
    start_time = time.time()
    
    predictions = model.predict(
        imgsz=image_size, 
        source=input_image, 
        conf=conf,
        save=save, 
        augment=augment
    )
    
    end_time = time.time()
    inference_time = (end_time - start_time) * 1000 # in ms
    
    df_predictions = transform_predict_to_df(predictions, model.model.names)
    
    return {
        "predictions": df_predictions,
        "inference_time_ms": round(inference_time, 2)
    }

def add_bboxs_on_img(image: Image, predict: pd.DataFrame) -> Image:
    """Add bounding boxes on the image."""
    annotator = Annotator(np.array(image))
    predict = predict.sort_values(by=['xmin'], ascending=True)

    for i, row in predict.iterrows():
        text = f"{row['name']}: {int(row['confidence']*100)}%"
        bbox = [row['xmin'], row['ymin'], row['xmax'], row['ymax']]
        annotator.box_label(bbox, text, color=colors(row['class'], True))
    
    return Image.fromarray(annotator.result())
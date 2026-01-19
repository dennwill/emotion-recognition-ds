import os
import torch
import json
import uuid
import cv2
import librosa
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer
from multimodal_base import CONFIG
from train_hierarchical_improved import HierarchicalFusionModel
from train_flat_improved import FlatFusionModel

app = FastAPI(title="Monolithic Emotion API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Loading Models on {device} ---")

PATH_HIER = "./data/improved_runs/hier_model_epoch_1.pth"
PATH_FLAT = "./data/improved_runs/flat_model_epoch_1.pth"

tokenizer = AutoTokenizer.from_pretrained(CONFIG["text_model"])

models = {}

# Load Hierarchical
if os.path.exists(PATH_HIER):
    print(f"[Info] Loading Hierarchical Model from {PATH_HIER}...")
    try:
        h = HierarchicalFusionModel(num_classes=5).to(device) 
        h.load_state_dict(torch.load(PATH_HIER, map_location=device))
        h.eval()
        models["hierarchical"] = h
        print("[Success] Hierarchical Model Loaded.")
    except Exception as e:
        print(f"[Error] Failed to load Hierarchical Model: {e}")

# Load Flat
if os.path.exists(PATH_FLAT):
    print(f"[Info] Loading Flat Model from {PATH_FLAT}...")
    try:
        # CHANGED: num_classes=5 (Matches your trained .pth file)
        f = FlatFusionModel(num_classes=5).to(device) 
        f.load_state_dict(torch.load(PATH_FLAT, map_location=device))
        f.eval()
        models["flat"] = f
        print("[Success] Flat Model Loaded.")
    except Exception as e:
        print(f"[Error] Failed to load Flat Model: {e}")

def load_audio_tensor(path):
    target_len = int(CONFIG["audio_duration"] * 16000)
    if path == "N/A" or not os.path.exists(path):
        return torch.zeros((1, target_len)).to(device)
    try:
        y, sr = librosa.load(path, sr=16000, duration=CONFIG["audio_duration"])
        y_tensor = torch.tensor(y, dtype=torch.float32)
        if y_tensor.shape[0] < target_len:
            pad = torch.zeros((target_len - y_tensor.shape[0],))
            y_tensor = torch.cat((y_tensor, pad))
        else:
            y_tensor = y_tensor[:target_len]
        return y_tensor.unsqueeze(0).to(device)
    except:
        return torch.zeros((1, target_len)).to(device)

def load_video_tensor(path):
    C, F, H, W = 3, CONFIG["video_frames"], 112, 112
    if path == "N/A" or not os.path.exists(path):
        return torch.zeros((1, C, F, H, W)).to(device)
    
    frames = []
    try:
        cap = cv2.VideoCapture(path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total_frames // F)
        count = 0
        while len(frames) < F:
            ret, frame = cap.read()
            if not ret: break
            if count % step == 0:
                frame = cv2.resize(frame, (H, W))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = frame / 255.0
                frames.append(frame)
            count += 1
        cap.release()
    except:
        pass
    
    if len(frames) < F:
        for _ in range(F - len(frames)):
            frames.append(np.zeros((H, W, 3)))
            
    tensor = torch.tensor(np.array(frames), dtype=torch.float32).permute(3, 0, 1, 2)
    return tensor.unsqueeze(0).to(device)

EMOTION_MAP = {
    0: "Angry", 1: "Happy", 2: "Neutral", 3: "Sad", 
    4: "Surprise",
}

# API
class InferenceRequest(BaseModel):
    text: str
    model_type: str = "hierarchical"
    audio_path: str = "N/A"
    video_path: str = "N/A"

# Redis simulation for testing
fake_db = {}

@app.post("/predict")
async def request_prediction(req: InferenceRequest):
    req_id = str(uuid.uuid4())
    if req.model_type not in models:
        raise HTTPException(status_code=400, detail="Model not loaded")
    
    try:
        text_enc = tokenizer(req.text, padding='max_length', max_length=50, truncation=True, return_tensors="pt")
        input_ids = text_enc['input_ids'].to(device)
        mask = text_enc['attention_mask'].to(device)
        audio = load_audio_tensor(req.audio_path)
        video = load_video_tensor(req.video_path)
        
        with torch.no_grad():
            output = models[req.model_type](input_ids, mask, audio, video)
            pred_idx = torch.argmax(output, dim=1).item()
            pred_label = EMOTION_MAP.get(pred_idx, "Unknown")
            
        result = {
            "id": req_id,
            "status": "success",
            "model": req.model_type,
            "prediction": f"{pred_label} (Index {pred_idx})"
        }
        
    except Exception as e:
        result = {"id": req_id, "status": "failed", "error": str(e)}
    
    # Store result in memory
    fake_db[req_id] = result
    
    return {"message": "Processed", "request_id": req_id}

@app.get("/result/{request_id}")
async def get_result(request_id: str):
    return fake_db.get(request_id, {"status": "processing"})
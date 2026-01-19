import os
import json
import redis
import torch
import cv2
import librosa
import numpy as np
from multimodal_base import CONFIG
from train_hierarchical import HierarchicalFusionModel
from train_flat import FlatFusionModel
from transformers import AutoTokenizer

# --- CONFIG ---
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
QUEUE_NAME = "inference_queue"
PATH_HIER = "./data/improved_runs/hier_model.pth"
PATH_FLAT = "./data/improved_runs/flat_model.pth"

# Map numeric labels to Emotion Names (Adjust based on your MELD label encoder)
EMOTION_MAP = {
    0: "Anger", 1: "Disgust", 2: "Fear", 3: "Joy", 
    4: "Neutral", 5: "Sadness", 6: "Surprise"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Worker starting on {device} ---")

# --- HELPER: REAL DATA LOADING ---
def load_audio_tensor(path):
    target_len = int(CONFIG["audio_duration"] * 16000)
    if path == "N/A" or not os.path.exists(path):
        return torch.zeros((1, target_len)).to(device) # Batch dim added
    try:
        y, sr = librosa.load(path, sr=16000, duration=CONFIG["audio_duration"])
        y_tensor = torch.tensor(y, dtype=torch.float32)
        if y_tensor.shape[0] < target_len:
            pad = torch.zeros((target_len - y_tensor.shape[0],))
            y_tensor = torch.cat((y_tensor, pad))
        else:
            y_tensor = y_tensor[:target_len]
        return y_tensor.unsqueeze(0).to(device) # Add batch dim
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
    
    # Pad if needed
    if len(frames) < F:
        for _ in range(F - len(frames)):
            frames.append(np.zeros((H, W, 3)))
            
    # (F, H, W, C) -> (C, F, H, W)
    tensor = torch.tensor(np.array(frames), dtype=torch.float32).permute(3, 0, 1, 2)
    return tensor.unsqueeze(0).to(device) # Add batch dim

# --- LOAD MODELS ---
def load_models():
    print("Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["text_model"])
    models = {}
    
    # Load Hierarchical
    if os.path.exists(PATH_HIER):
        print(f"Loading Hierarchical from {PATH_HIER}...")
        h = HierarchicalFusionModel(num_classes=7)
        h.load_state_dict(torch.load(PATH_HIER, map_location=device))
        h.to(device).eval()
        models["hierarchical"] = h
    
    # Load Flat
    if os.path.exists(PATH_FLAT):
        print(f"Loading Flat from {PATH_FLAT}...")
        f = FlatFusionModel(num_classes=7)
        f.load_state_dict(torch.load(PATH_FLAT, map_location=device))
        f.to(device).eval()
        models["flat"] = f
        
    return models, tokenizer

models, tokenizer = load_models()
r = redis.Redis(host=REDIS_HOST, port=6379, db=0)

def process_task():
    print(f"Worker listening on '{QUEUE_NAME}'...")
    while True:
        task = r.blpop(QUEUE_NAME, timeout=0)
        if task:
            _, data_json = task
            data = json.loads(data_json)
            req_id = data['id']
            m_type = data.get('model_type', 'hierarchical')
            
            print(f"Processing {req_id} [{m_type}]...")

            if m_type not in models:
                r.set(req_id, json.dumps({"status": "failed", "error": "Model not loaded"}))
                continue

            try:
                # 1. Process Inputs (REAL DATA)
                # Text
                text_enc = tokenizer(data['text'], padding='max_length', max_length=50, truncation=True, return_tensors="pt")
                input_ids = text_enc['input_ids'].to(device)
                mask = text_enc['attention_mask'].to(device)
                
                # Audio & Video (Files)
                audio = load_audio_tensor(data.get('audio_path', 'N/A'))
                video = load_video_tensor(data.get('video_path', 'N/A'))

                # 2. Inference
                with torch.no_grad():
                    output = models[m_type](input_ids, mask, audio, video)
                    pred_idx = torch.argmax(output, dim=1).item()
                    pred_label = EMOTION_MAP.get(pred_idx, "Unknown")

                result = {
                    "id": req_id, 
                    "status": "success", 
                    "model": m_type, 
                    "prediction": f"{pred_label} (Index {pred_idx})"
                }
            
            except Exception as e:
                print(f"Error: {e}")
                result = {"id": req_id, "status": "failed", "error": str(e)}

            r.set(req_id, json.dumps(result))

if __name__ == "__main__":
    process_task()
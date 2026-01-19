import json
import uuid
import redis
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Distributed Emotion Recognition System")

REDIS_HOST = "redis"
r = redis.Redis(host=REDIS_HOST, port=6379, db=0)
QUEUE_NAME = "inference_queue"

class InferenceRequest(BaseModel):
    text: str
    audio_url: str = "N/A"
    video_url: str = "N/A"

@app.post("/predict")
async def request_prediction(req: InferenceRequest):
    """
    Producer: Pushes a task to the distributed queue.
    """
    req_id = str(uuid.uuid4())
    
    task_payload = {
        "id": req_id,
        "text": req.text,
        "audio_path": req.audio_url,
        "video_path": req.video_url
    }
    
    r.rpush(QUEUE_NAME, json.dumps(task_payload))
    
    return {"message": "Request Queued", "request_id": req_id, "status": "pending"}

@app.get("/result/{request_id}")
async def get_result(request_id: str):
    """
    Client Polling: Checks if the Worker has finished the job.
    """
    result = r.get(request_id)
    
    if result is None:
        return {"status": "processing", "message": "Result not ready yet."}
    
    return json.loads(result)
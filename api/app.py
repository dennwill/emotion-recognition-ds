from fastapi import FastAPI, BackgroundTasks
import main

app = FastAPI()

@app.get("/")
def home():
    return {"status": "Fusion Training API Ready"}

@app.post("/train")
async def trigger_training(background_tasks: BackgroundTasks):
    """
    Triggers the full training loop in the background.
    """
    background_tasks.add_task(main.run_training_pipeline)
    return {"message": "Training started. Check Docker logs for progress."}
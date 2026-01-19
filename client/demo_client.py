import requests
import time
import os

API_URL = "http://localhost:8000"

def run_demo():
    print("\n--- MULTIMODAL EMOTION RECOGNITION DEMO ---")
    
    # 1. Gather Inputs
    text_input = input("1. Enter Transcript Text (what was said): ")
    
    # Video Path (e.g., ./data/test_clip.mp4)
    while True:
        video_path = input("2. Enter Video Path (or 'N/A'): ").strip()
        if video_path == "N/A" or os.path.exists(video_path):
            break
        print(f"   [Error] File not found: {video_path}")

    # Audio Path (Optional)
    audio_path = video_path 

    # Model Selection
    while True:
        model_choice = input("3. Choose Model (flat / hierarchical): ").lower().strip()
        if model_choice in ["flat", "hierarchical"]:
            break
        print("   Please type 'flat' or 'hierarchical'")

    # 2. Send Request
    payload = {
        "text": text_input,
        "model_type": model_choice,
        "video_path": video_path,
        "audio_path": audio_path
    }
    
    print("\n[Client] Sending Request to API...")
    try:
        res = requests.post(f"{API_URL}/predict", json=payload)
        if res.status_code != 200:
            print(f"API Error: {res.text}")
            return
            
        data = res.json()
        req_id = data['request_id']
        print(f"[Client] Job Queued! ID: {req_id}")
        
        # 3. Poll for Result
        print("[Client] Waiting for Worker...")
        for i in range(20): # Wait up to 20 seconds
            time.sleep(1)
            result = requests.get(f"{API_URL}/result/{req_id}").json()
            
            if result.get("status") == "success":
                print("\n" + "="*30)
                print(f"FINAL PREDICTION: {result['prediction']}")
                print(f"Model Used:       {result.get('model')}")
                print("="*30 + "\n")
                return
            elif result.get("status") == "failed":
                print(f"\n[Error] Worker Failed: {result.get('error')}")
                return
            
            print(f"   Processing... ({i+1}s)")
            
    except Exception as e:
        print(f"\n[Connection Error] Is the API running? {e}")

if __name__ == "__main__":
    run_demo()
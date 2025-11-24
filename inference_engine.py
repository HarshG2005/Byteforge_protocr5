import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
import cv2
import os
import glob
import time
import json
import numpy as np

# Create temp directory if it doesn't exist
os.makedirs("temp", exist_ok=True)

def get_latest_model():
    """Finds the most recently saved model checkpoint."""
    list_of_files = glob.glob('./models/*.zip') 
    if not list_of_files:
        return None
    latest_file = max(list_of_files, key=os.path.getctime)
    return latest_file

def run_inference():
    print("Starting Inference Engine...")
    
    latest_model = get_latest_model()
    if not latest_model:
        print("No model found.")
        with open("temp/status.json", "w") as f:
            json.dump({"status": "error", "message": "No model found"}, f)
        return

    print(f"Loading model: {latest_model}")
    model = PPO.load(latest_model)
    
    print("Creating environment...")
    env = gym.make("MiniWorld-OneRoom-v0", render_mode="rgb_array")
    obs, _ = env.reset()
    
    # Video Recorder Setup
    video_path = "temp/recording.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 20.0, (640, 480))
    
    step_count = 0
    
    try:
        while True:
            # AI Decides Action
            action, _ = model.predict(obs)
            
            # World Updates
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render View
            frame = env.render()
            # Resize for faster streaming
            frame = cv2.resize(frame, (640, 480))
            
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Write to video
            out.write(frame_bgr)
            
            # Atomic write: write to temp file then rename
            try:
                cv2.imwrite("temp/live_feed_tmp.jpg", frame_bgr)
                os.replace("temp/live_feed_tmp.jpg", "temp/live_feed.jpg")
            except PermissionError:
                pass # Windows file lock conflict, skip frame
            except Exception as e:
                print(f"Frame write error: {e}")
            
            # Update status
            status = {
                "status": "running",
                "step": step_count,
                "reward": float(reward),
                "model": os.path.basename(latest_model)
            }
            
            # Atomic write for status
            try:
                with open("temp/status_tmp.json", "w") as f:
                    json.dump(status, f)
                os.replace("temp/status_tmp.json", "temp/status.json")
            except PermissionError:
                pass # Windows file lock conflict
            except Exception as e:
                print(f"Status write error: {e}")
            
            step_count += 1
            
            if terminated or truncated:
                obs, _ = env.reset()
                
            # Cap frame rate slightly to save CPU
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        env.close()
        out.release()
        print(f"Environment closed. Video saved to {video_path}")

if __name__ == "__main__":
    run_inference()

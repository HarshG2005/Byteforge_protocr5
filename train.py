import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
import os
import time

# --- CONFIGURATION ---
LOG_DIR = "./logs/"
MODEL_DIR = "./models/"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# --- CUSTOM CALLBACK FOR REAL-TIME LOGGING ---
class StreamlitCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(StreamlitCallback, self).__init__(verbose)
        self.n_steps = 0

    def _on_step(self) -> bool:
        self.n_steps += 1
        # Slow down training slightly so the dashboard can catch up 
        # (Remove this line for max speed)
        # time.sleep(0.002) 
        return True

# --- MAIN TRAINING LOOP ---
def start_training():
    print("🚀 ByteForge Engine Starting...")
    print("--------------------------------")
    print("1. Initializing 3D Environment (MiniWorld)...")
    
    # Create the 3D environment (One Room task)
    env = gym.make("MiniWorld-OneRoom-v0", render_mode="rgb_array")
    
    # Wrap environment to log data for the dashboard
    env = Monitor(env, LOG_DIR)

    print("2. Initializing PPO Agent (Brain)...")
    # CnnPolicy is crucial! It tells the AI to use "Computer Vision" (CNN) 
    # to understand the 3D images it sees.
    model = PPO(
        "CnnPolicy", 
        env, 
        verbose=1, 
        tensorboard_log="./tensorboard_logs/",
        learning_rate=0.0003,
        n_steps=2048,
    )

    # Save a checkpoint every 1000 steps so the dashboard can load the latest brain
    checkpoint_callback = CheckpointCallback(
        save_freq=1000, 
        save_path=MODEL_DIR, 
        name_prefix='byteforge_agent'
    )

    print("3. Training Started! (Press Ctrl+C to stop)")
    print("   -> Go run 'streamlit run app.py' to watch it live.")
    
    try:
        # Train for 100,000 steps (approx 10-15 mins on CPU)
        model.learn(total_timesteps=100000, callback=[checkpoint_callback, StreamlitCallback()])
        model.save("byteforge_final_model")
        print("✅ Training Complete! Model saved.")
    except KeyboardInterrupt:
        print("\n⚠️ Training Interrupted. Saving current progress...")
        model.save("byteforge_interrupted_model")
    finally:
        env.close()

if __name__ == "__main__":
    start_training()
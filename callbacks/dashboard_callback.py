import os
import cv2
import json
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from config import PATHS

class DashboardCallback(BaseCallback):
    """
    Custom callback for the NeuroNav Dashboard.
    - Saves rendered frames to `temp/live_feed.jpg`
    - Saves training metrics to `temp/status.json`
    """
    
    def __init__(self, render_freq: int = 20, verbose: int = 0):
        super(DashboardCallback, self).__init__(verbose)
        self.render_freq = render_freq
        self.os_path_temp = PATHS["temp"]
        os.makedirs(self.os_path_temp, exist_ok=True)
        
    def _on_step(self) -> bool:
        # Render frame for dashboard
        if self.n_calls % self.render_freq == 0:
            try:
                # Get frame from environment
                # Handle Vectorized Environment
                screens = self.training_env.render()
                
                # If SubprocVecEnv, it returns a list of images (one per env)
                if isinstance(screens, list) or (isinstance(screens, np.ndarray) and len(screens.shape) == 4):
                    frame = screens[0] # Just take the first env
                else:
                    frame = screens
                
                if frame is not None:
                    # Convert RGB to BGR for OpenCV
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frame_bgr = cv2.resize(frame_bgr, (640, 480))
                    
                    # Atomic write
                    t_path = os.path.join(self.os_path_temp, "live_feed_tmp.jpg")
                    f_path = os.path.join(self.os_path_temp, "live_feed.jpg")
                    cv2.imwrite(t_path, frame_bgr)
                    os.replace(t_path, f_path)
            except Exception as e:
                pass
                
        # Save Status periodically (every 100 steps)
        if self.n_calls % 100 == 0:
            try:
                # Extract some metrics
                # locals() contains 'infos', 'rewards', etc.
                rewards = self.locals.get("rewards")
                current_reward = float(np.mean(rewards)) if rewards is not None else 0.0
                
                status = {
                    "status": "training",
                    "step": self.num_timesteps,
                    "episode": "N/A", # Hard to access exact episode count in logging
                    "reward": current_reward,
                    "environment": "Training...",
                    "model": "RecurrentPPO (Training)",
                }
                
                t_status = os.path.join(self.os_path_temp, "status_tmp.json")
                f_status = os.path.join(self.os_path_temp, "status.json")
                with open(t_status, "w") as f:
                    json.dump(status, f)
                os.replace(t_status, f_status)
            except:
                pass
                
        return True

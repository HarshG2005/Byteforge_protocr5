"""
NeuroNav Inference Engine v2.0
Runs trained models with exploration tracking and enhanced telemetry.
"""

import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
import cv2
import os
import glob
import time
import json
import numpy as np

# Import configuration
from config import ENV_CONFIGS, PATHS, DEFAULT_ENV
from config import ENV_CONFIGS, PATHS, DEFAULT_ENV
from wrappers.exploration_reward import ExplorationRewardWrapper
from models.activation_hook import ActivationHook
from utils.voxel_map import VoxelMapper



def get_latest_model() -> str:
    """Finds the most recently saved model checkpoint."""
    list_of_files = glob.glob(os.path.join(PATHS["models"], "*.zip"))
    if not list_of_files:
        return None
    latest_file = max(list_of_files, key=os.path.getctime)
    return latest_file


def run_inference(env_difficulty: str = DEFAULT_ENV, use_exploration_wrapper: bool = True):
    """
    Run inference with the latest trained model.
    
    Args:
        env_difficulty: Environment difficulty level
        use_exploration_wrapper: Whether to track exploration metrics
    """
    print("🚀 NeuroNav Inference Engine v2.0")
    print("=" * 50)
    
    # Create temp directory
    os.makedirs(PATHS["temp"], exist_ok=True)
    
    # Find latest model
    latest_model = get_latest_model()
    if not latest_model:
        print("❌ No model found in", PATHS["models"])
        with open(os.path.join(PATHS["temp"], "status.json"), "w") as f:
            json.dump({"status": "error", "message": "No model found"}, f)
        return

    print(f"📦 Loading model: {os.path.basename(latest_model)}")
    
    # Try loading as RecurrentPPO first, then fallback to PPO
    try:
        model = RecurrentPPO.load(latest_model)
        print("   ✅ Loaded as RecurrentPPO (LSTM)")
    except Exception:
        try:
            model = PPO.load(latest_model)
            print("   ✅ Loaded as Standard PPO")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return
    
    # --- Register Activation Hook ---
    hook = ActivationHook()
    # We want to hook into the CNN feature extractor
    # Start by inspecting structure (for debug) or just hook usage
    # PPO/RecurrentPPO -> policy -> features_extractor -> cnn
    try:
        hook.register(model.policy.features_extractor.cnn)
        print("   🧠 Brain Activity Hook registered")
    except Exception as e:
        print(f"   ⚠️ Could not register hook on CNN: {e}")

    # --- Initialize 3D Mapper ---
    voxel_mapper = VoxelMapper(width=80, height=60, max_points=5000)
    
    # Get environment config
    env_config = ENV_CONFIGS.get(env_difficulty, ENV_CONFIGS[DEFAULT_ENV])
    env_name = env_config["name"]
    print(f"🌍 Environment: {env_name}")
    
    # Create environment
    env = gym.make(env_name, render_mode="rgb_array")
    
    # Optionally wrap with exploration tracking
    if use_exploration_wrapper:
        env = ExplorationRewardWrapper(env)
        print("🔍 Exploration tracking: ENABLED")
    
    obs, _ = env.reset()
    
    # Video Recorder Setup
    video_path = os.path.join(PATHS["temp"], "recording.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 20.0, (640, 480))
    
    step_count = 0
    episode_count = 0
    episode_reward = 0.0
    
    print("=" * 50)
    print("▶ Inference Running... Press Ctrl+C to stop")
    print("=" * 50)
    
    try:
        while True:
            # AI Decides Action
            action, _ = model.predict(obs)
            
            # Environment Step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            
            # Render Frame
            frame = env.render()
            frame = cv2.resize(frame, (640, 480))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Write to video
            out.write(frame_bgr)
            
            # Atomic write for live feed
            try:
                temp_path = os.path.join(PATHS["temp"], "live_feed_tmp.jpg")
                final_path = os.path.join(PATHS["temp"], "live_feed.jpg")
                cv2.imwrite(temp_path, frame_bgr)
                os.replace(temp_path, final_path)
            except (PermissionError, Exception) as e:
                pass  # Skip frame on file lock
                
            # --- Visualize Brain Activity ---
            try:
                activations = hook.get_activations()
                if activations:
                    # We usually get keys like '0', '2', '4' for NatureCNN layers
                    # Let's visualize the first layer (0) which has 32 filters
                    first_layer_acts = None
                    for name, act in activations.items():
                        # '0' is usually the first Conv2d
                        if name == '0' or 'conv' in name.lower(): 
                           first_layer_acts = act[0] # Take first item in batch -> (32, H, W)
                           break
                    
                    if first_layer_acts is not None:
                        # Create a grid of images
                        # 32 filters -> 4x8 grid
                        n_filters = first_layer_acts.shape[0]
                        n_cols = 8
                        n_rows = (n_filters + n_cols - 1) // n_cols
                        
                        cell_h, cell_w = first_layer_acts.shape[1], first_layer_acts.shape[2]
                        grid_h, grid_w = n_rows * cell_h, n_cols * cell_w
                        
                        grid_img = np.zeros((grid_h, grid_w), dtype=np.float32)
                        
                        for idx in range(n_filters):
                            r, c = divmod(idx, n_cols)
                            # Normalize 0-1
                            f_map = first_layer_acts[idx].numpy()
                            f_min, f_max = f_map.min(), f_map.max()
                            if f_max > f_min:
                                f_map = (f_map - f_min) / (f_max - f_min)
                            
                            grid_img[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w] = f_map
                            
                        # Apply colormap
                        grid_img_uint8 = (grid_img * 255).astype(np.uint8)
                        # Resize for better visibility (e.g. 4x zoom)
                        scale = 4
                        grid_img_resized = cv2.resize(grid_img_uint8, (grid_w * scale, grid_h * scale), interpolation=cv2.INTER_NEAREST)
                        brain_heatmap = cv2.applyColorMap(grid_img_resized, cv2.COLORMAP_VIRIDIS)
                        
                        # Save atomic
                        t_brain = os.path.join(PATHS["temp"], "brain_tmp.jpg")
                        f_brain = os.path.join(PATHS["temp"], "brain_activity.jpg")
                        cv2.imwrite(t_brain, brain_heatmap)
                        os.replace(t_brain, f_brain)
            except Exception as e:
                # pass # print(f"Viz error: {e}") 
                pass

            # --- 3D Mapping ---
            try:
                # Capture Depth
                depth_frame = env.unwrapped.render_depth()
                
                # Capture RGB (already have 'frame' but let's downsample it)
                # Ensure frame matches depth aspect ratio if possible, or just use center crop
                # MiniWorld render_depth returns usually specific size.
                
                # Get Agent State
                agent = env.unwrapped.agent
                pos = agent.pos
                rot = agent.dir # In radians
                
                # Add to mapper
                # We need to ensure types are correct. depth_frame might be None if failed.
                if depth_frame is not None:
                     # Resize frame to match depth mapper init (80x60)
                     rgb_small = cv2.resize(frame, (80, 60))
                     depth_small = cv2.resize(depth_frame, (80, 60))
                     
                     voxel_mapper.add_frame(depth_small, rgb_small, pos, rot)
                     
                # Periodically save point cloud (every 10 steps)
                if step_count % 10 == 0:
                    pcl_data = voxel_mapper.points # Use simple list access or method
                    # Method is get_point_cloud() which returns dict
                    pcl_dict = {"points": voxel_mapper.points, "colors": voxel_mapper.colors}
                    
                    t_pcl = os.path.join(PATHS["temp"], "pcl_tmp.json")
                    f_pcl = os.path.join(PATHS["temp"], "pcl.json")
                    with open(t_pcl, "w") as f:
                        json.dump(pcl_dict, f)
                    os.replace(t_pcl, f_pcl)
            except Exception as e:
                # print(f"3D Map Error: {e}")
                pass

            
            # Build status object
            status = {
                "status": "running",
                "step": step_count,
                "episode": episode_count,
                "reward": float(reward),
                "episode_reward": float(episode_reward),
                "model": os.path.basename(latest_model),
                "environment": env_name,
            }
            
            # Add exploration data if available
            if use_exploration_wrapper and "exploration" in info:
                status["exploration"] = info["exploration"]
            
            # Atomic write for status
            try:
                temp_status = os.path.join(PATHS["temp"], "status_tmp.json")
                final_status = os.path.join(PATHS["temp"], "status.json")
                with open(temp_status, "w") as f:
                    json.dump(status, f, default=str)
                os.replace(temp_status, final_status)
            except (PermissionError, Exception) as e:
                pass
            
            # Save exploration data separately for visualization
            if use_exploration_wrapper:
                try:
                    exploration_data = env.get_exploration_data()
                    temp_exp = os.path.join(PATHS["temp"], "exploration_tmp.json")
                    final_exp = os.path.join(PATHS["temp"], "exploration.json")
                    with open(temp_exp, "w") as f:
                        json.dump(exploration_data, f, default=str)
                    os.replace(temp_exp, final_exp)
                except Exception:
                    pass
            
            step_count += 1
            
            # Episode Reset
            if terminated or truncated:
                episode_count += 1
                print(f"📊 Episode {episode_count} complete | Reward: {episode_reward:.2f}")
                
                if use_exploration_wrapper:
                    exploration_data = env.get_exploration_data()
                    print(f"   🗺️ Coverage: {exploration_data['coverage']*100:.1f}%")
                    print(f"   📍 Cells visited: {len(exploration_data['visited_cells'])}")
                
                episode_reward = 0.0
                obs, _ = env.reset()
            
            # Frame rate cap
            time.sleep(0.05)
            
    except KeyboardInterrupt:
        print("\n⏹ Stopping inference...")
    finally:
        env.close()
        out.release()
        print(f"💾 Video saved to: {video_path}")
        print(f"📊 Total steps: {step_count} | Episodes: {episode_count}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="NeuroNav Inference")
    parser.add_argument(
        "--env", 
        type=str, 
        default=DEFAULT_ENV,
        choices=list(ENV_CONFIGS.keys()),
        help="Environment difficulty"
    )
    parser.add_argument(
        "--no-exploration",
        action="store_true",
        help="Disable exploration tracking"
    )
    
    args = parser.parse_args()
    run_inference(env_difficulty=args.env, use_exploration_wrapper=not args.no_exploration)

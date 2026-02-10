"""
NeuroNav Training Script v2.0
Enhanced with parallel environments and configurable settings.
"""

import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed
import os
import time

# Import configuration
from config import ENV_CONFIGS, TRAINING_CONFIG, PATHS, DEFAULT_ENV
from config import ENV_CONFIGS, TRAINING_CONFIG, PATHS, DEFAULT_ENV
from models.memory_extractor import get_memory_policy_kwargs
from models.recurrent_agent import create_recurrent_agent
from wrappers.exploration_reward import ExplorationRewardWrapper
from callbacks.dashboard_callback import DashboardCallback



# --- HELPER FUNCTION FOR PARALLEL ENVS ---
def make_env(env_id: str, rank: int, seed: int = 0, use_rnd: bool = False):
    """
    Factory function to create a single environment.
    Used by SubprocVecEnv for parallel training.
    """
    def _init():
        env = gym.make(env_id, render_mode="rgb_array")
        if use_rnd:
            env = ExplorationRewardWrapper(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed)
    return _init


# --- CUSTOM CALLBACK FOR LOGGING ---
class ProgressCallback(BaseCallback):
    """Custom callback for tracking training progress."""
    
    def __init__(self, verbose=0):
        super(ProgressCallback, self).__init__(verbose)
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        # Log progress every rollout
        if self.verbose > 0:
            print(f"Rollout complete. Total timesteps: {self.num_timesteps}")


# --- MAIN TRAINING FUNCTION ---
def start_training(env_difficulty: str = DEFAULT_ENV, use_parallel: bool = True, use_memory: bool = False, use_recurrent: bool = False, use_rnd: bool = False, resume_path: str = None):

    """
    Main training function with parallel environment support.
    
    Args:
        env_difficulty: 'easy', 'medium', 'hard', or 'hallway'
        use_parallel: Whether to use parallel environments (recommended)
        use_memory: Whether to use legacy memory-augmented policy (MemoryCNN)
        use_recurrent: Whether to use RecurrentPPO (LSTM)
    """
    print("🚀 NeuroNav Engine v2.0 Starting...")
    print("=" * 50)
    
    # Get environment config
    env_config = ENV_CONFIGS.get(env_difficulty, ENV_CONFIGS[DEFAULT_ENV])
    env_name = env_config["name"]
    n_envs = TRAINING_CONFIG["n_envs"] if use_parallel else 1
    
    print(f"📍 Environment: {env_name} ({env_difficulty})")
    print(f"🔄 Parallel Envs: {n_envs}")
    print(f"🔄 Parallel Envs: {n_envs}")
    if use_recurrent:
        print(f"🧠 Agent Architecture: RecurrentPPO (LSTM)")
    elif use_memory:
        print(f"🧠 Agent Architecture: PPO + MemoryCNN (Legacy)")
    else:
        print(f"🧠 Agent Architecture: Standard PPO")
        
    print(f"🔍 RND Exploration: {'ENABLED' if use_rnd else 'DISABLED'}")
    print(f"📊 Total Timesteps: {TRAINING_CONFIG['total_timesteps']:,}")
    print("=" * 50)
    
    # Create directories
    for path in PATHS.values():
        os.makedirs(path, exist_ok=True)
    
    # --- ENVIRONMENT SETUP ---
    print("1. Initializing Environment(s)...")
    
    if use_parallel and n_envs > 1:
        # Create parallel environments using SubprocVecEnv
        env = SubprocVecEnv([make_env(env_name, i, use_rnd=use_rnd) for i in range(n_envs)])
        env = VecMonitor(env, PATHS["logs"])
        print(f"   ✅ Created {n_envs} parallel environments")
    else:
        # Single environment (for debugging)
        env = gym.make(env_name, render_mode="rgb_array")
        if use_rnd:
            env = ExplorationRewardWrapper(env)
        env = Monitor(env, PATHS["logs"])
        print("   ✅ Created single environment")
    
    # --- MODEL SETUP ---
    if resume_path and os.path.exists(resume_path):
        print(f"2. Resuming from Checkpoint: {resume_path}...")
        try:
            if use_recurrent:
                model = RecurrentPPO.load(resume_path, env=env)
                print("   ✅ RecurrentPPO Model loaded successfully")
            else:
                model = PPO.load(resume_path, env=env)
                print("   ✅ PPO Model loaded successfully")
                
            # Update learning rate if needed (optional)
            # model.learning_rate = TRAINING_CONFIG["learning_rate"]
            
        except Exception as e:
            print(f"   ❌ Error loading model: {e}")
            print("   Exiting...")
            return
            
    elif use_recurrent:
        print("2. Initializing New Agent...")
        model = create_recurrent_agent(
            env, 
            verbose=1, 
            tensorboard_log=PATHS["tensorboard"]
        )
        print("   ✅ RecurrentPPO Agent initialized (LSTM Policy)")
        
    else:
        print("2. Initializing New Agent...")
        # Standard PPO Setup
        # Determine policy kwargs based on memory flag
        policy_kwargs = get_memory_policy_kwargs() if use_memory else None
        policy_type = "CnnPolicy"
        
        model = PPO(
            policy_type,
            env,
            verbose=1,
            tensorboard_log=PATHS["tensorboard"],
            learning_rate=TRAINING_CONFIG["learning_rate"],
            n_steps=TRAINING_CONFIG["n_steps"],
            batch_size=TRAINING_CONFIG["batch_size"],
            n_epochs=TRAINING_CONFIG["n_epochs"],
            gamma=TRAINING_CONFIG["gamma"],
            gae_lambda=TRAINING_CONFIG["gae_lambda"],
            clip_range=TRAINING_CONFIG["clip_range"],
            ent_coef=TRAINING_CONFIG["ent_coef"],
            policy_kwargs=policy_kwargs,
        )
        
        if use_memory:
            print("   ✅ PPO Agent initialized with MemoryCNN (CNN+LSTM)")
        else:
            print("   ✅ PPO Agent initialized with CnnPolicy")

    
    # --- CALLBACKS ---
    checkpoint_callback = CheckpointCallback(
        save_freq=max(TRAINING_CONFIG["save_freq"] // n_envs, 1),
        save_path=PATHS["models"],
        name_prefix=TRAINING_CONFIG["checkpoint_prefix"],
    )
    
    progress_callback = ProgressCallback(verbose=1)
    # Render every 2 steps for smoother dashboard video (25 FPS if env runs at 50 SPS)
    dashboard_callback = DashboardCallback(render_freq=2) 

    
    # --- TRAINING ---
    print("3. Training Started!")
    print("   → Run 'streamlit run app.py' to monitor")
    print("   → Watching LIVE TRAINING on dashboard!")
    print("   → Press Ctrl+C to stop and save\n")
    
    try:
        model.learn(
            total_timesteps=TRAINING_CONFIG["total_timesteps"],
            callback=[checkpoint_callback, progress_callback, dashboard_callback],
            progress_bar=True,
            reset_num_timesteps=not bool(resume_path) # Don't reset if resuming
        )
        model.save(os.path.join(PATHS["models"], "neuronav_final_model"))
        print("\n✅ Training Complete! Model saved.")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training Interrupted. Saving current progress...")
        model.save(os.path.join(PATHS["models"], "neuronav_interrupted_model"))
        
    finally:
        env.close()
        print("🏁 Environment closed.")


# --- ENTRY POINT ---
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="NeuroNav Training")
    parser.add_argument(
        "--env", 
        type=str, 
        default=DEFAULT_ENV,
        choices=list(ENV_CONFIGS.keys()),
        help="Environment difficulty (easy/medium/hard/hallway)"
    )
    parser.add_argument(
        "--single", 
        action="store_true",
        help="Use single environment instead of parallel (for debugging)"
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Use legacy memory-augmented policy (CNN+LSTM)"
    )
    parser.add_argument(
        "--recurrent",
        action="store_true",
        help="Use RecurrentPPO (True LSTM support via sb3-contrib)"
    )
    parser.add_argument(
        "--rnd",
        action="store_true",
        help="Enable Random Network Distillation (RND) for intrinsic rewards"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a model checkpoint to resume training from"
    )

    
    args = parser.parse_args()
    
    # Sanity check
    if args.memory and args.recurrent:
        print("⚠️ WARNING: Both --memory and --recurrent selected. Defaulting to --recurrent (RecurrentPPO).")
        args.memory = False
        
    start_training(
        env_difficulty=args.env, 
        use_parallel=not args.single,
        use_memory=args.memory,
        use_recurrent=args.recurrent,
        use_rnd=args.rnd,
        resume_path=args.resume
    )

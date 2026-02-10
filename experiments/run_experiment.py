"""
NeuroNav Experiment Runner
Run experiments from YAML configuration files with standardized logging.
"""

import argparse
import os
import yaml
import json
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.evaluation import evaluate_policy

# Import project modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PATHS
from wrappers.exploration_reward import ExplorationRewardWrapper
from models.memory_extractor import get_memory_policy_kwargs


class ExperimentCallback(BaseCallback):
    """Callback for tracking experiment metrics."""
    
    def __init__(self, experiment_name: str, results_dir: str, verbose=0):
        super().__init__(verbose)
        self.experiment_name = experiment_name
        self.results_dir = results_dir
        self.metrics = {
            "timesteps": [],
            "episode_rewards": [],
            "episode_lengths": [],
            "coverage": [],
        }
        
    def _on_step(self) -> bool:
        # Log episode info when available
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.metrics["timesteps"].append(self.num_timesteps)
                self.metrics["episode_rewards"].append(info["episode"]["r"])
                self.metrics["episode_lengths"].append(info["episode"]["l"])
                
                # Log exploration coverage if available
                if "exploration" in info:
                    self.metrics["coverage"].append(info["exploration"].get("coverage", 0))
        return True
    
    def _on_training_end(self) -> None:
        # Save metrics to JSON
        metrics_path = os.path.join(self.results_dir, f"{self.experiment_name}_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"📊 Metrics saved to {metrics_path}")


def make_env(env_name: str, rank: int, use_exploration: bool = False, seed: int = 0):
    """Factory function for creating environments."""
    def _init():
        env = gym.make(env_name, render_mode="rgb_array")
        if use_exploration:
            env = ExplorationRewardWrapper(env)
        env.reset(seed=seed + rank)
        return env
    set_random_seed(seed)
    return _init


def run_experiment(config_path: str, seed: int = 42):
    """Run a single experiment from config file."""
    
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    exp_name = config["experiment"]["name"]
    print(f"\n{'='*60}")
    print(f"🧪 EXPERIMENT: {exp_name}")
    print(f"📝 {config['experiment']['description']}")
    print(f"{'='*60}\n")
    
    # Setup directories
    results_dir = os.path.join(PATHS.get("experiments", "./experiments"), "results", exp_name)
    os.makedirs(results_dir, exist_ok=True)
    
    # Save config copy
    config_copy_path = os.path.join(results_dir, "config.yaml")
    with open(config_copy_path, "w") as f:
        yaml.dump(config, f)
    
    # Environment setup
    env_name = config["environment"]["name"]
    n_envs = config["training"]["n_envs"]
    use_exploration = config["agent"].get("use_exploration_reward", False)
    use_memory = config["agent"].get("use_memory", False)
    
    print(f"🌍 Environment: {env_name}")
    print(f"🔄 Parallel Envs: {n_envs}")
    print(f"🔍 Exploration Reward: {'ON' if use_exploration else 'OFF'}")
    print(f"🧠 Memory Module: {'ON' if use_memory else 'OFF'}")
    print()
    
    # Create environments
    if n_envs > 1:
        env = SubprocVecEnv([make_env(env_name, i, use_exploration, seed) for i in range(n_envs)])
        env = VecMonitor(env, results_dir)
    else:
        env = DummyVecEnv([make_env(env_name, 0, use_exploration, seed)])
        env = VecMonitor(env, results_dir)
    
    # Create eval environment
    eval_env = DummyVecEnv([make_env(env_name, 0, use_exploration, seed + 100)])
    
    # Policy setup
    policy_kwargs = get_memory_policy_kwargs() if use_memory else None
    
    # Create model
    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        tensorboard_log=os.path.join(results_dir, "tensorboard"),
        learning_rate=config["training"]["learning_rate"],
        n_steps=config["training"]["n_steps"],
        batch_size=config["training"]["batch_size"],
        n_epochs=config["training"]["n_epochs"],
        gamma=config["training"]["gamma"],
        gae_lambda=config["training"]["gae_lambda"],
        clip_range=config["training"]["clip_range"],
        ent_coef=config["training"]["ent_coef"],
        policy_kwargs=policy_kwargs,
        seed=seed,
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=max(config["output"]["save_freq"] // n_envs, 1),
        save_path=results_dir,
        name_prefix=config["output"]["model_prefix"],
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=results_dir,
        log_path=results_dir,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
    )
    
    experiment_callback = ExperimentCallback(exp_name, results_dir, verbose=1)
    
    # Training
    start_time = time.time()
    print("🚀 Training started...")
    
    try:
        model.learn(
            total_timesteps=config["training"]["total_timesteps"],
            callback=[checkpoint_callback, eval_callback, experiment_callback],
            progress_bar=True,
        )
        
        # Save final model
        final_model_path = os.path.join(results_dir, f"{exp_name}_final")
        model.save(final_model_path)
        print(f"\n✅ Training complete! Model saved to {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted!")
        model.save(os.path.join(results_dir, f"{exp_name}_interrupted"))
    
    finally:
        training_time = time.time() - start_time
        
        # Final evaluation
        print("\n📊 Running final evaluation...")
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
        
        # Save summary
        summary = {
            "experiment": exp_name,
            "training_time_seconds": training_time,
            "total_timesteps": config["training"]["total_timesteps"],
            "final_mean_reward": float(mean_reward),
            "final_std_reward": float(std_reward),
            "config": config,
            "timestamp": datetime.now().isoformat(),
        }
        
        summary_path = os.path.join(results_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"📈 RESULTS: {exp_name}")
        print(f"   Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"   Training Time: {training_time/60:.1f} minutes")
        print(f"{'='*60}\n")
        
        env.close()
        eval_env.close()
        
    return summary


def run_all_experiments(configs_dir: str = "experiments/configs", seed: int = 42):
    """Run all experiments in the configs directory."""
    
    config_files = list(Path(configs_dir).glob("*.yaml"))
    
    if not config_files:
        print(f"No config files found in {configs_dir}")
        return
    
    print(f"🧪 Found {len(config_files)} experiments to run")
    
    results = []
    for config_file in sorted(config_files):
        try:
            result = run_experiment(str(config_file), seed)
            results.append(result)
        except Exception as e:
            print(f"❌ Error running {config_file}: {e}")
    
    # Save combined results
    combined_path = os.path.join(PATHS.get("experiments", "./experiments"), "results", "all_experiments.json")
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ All experiments complete! Results saved to {combined_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroNav Experiment Runner")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to specific experiment config (runs all if not specified)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    if args.config:
        run_experiment(args.config, args.seed)
    else:
        run_all_experiments(seed=args.seed)

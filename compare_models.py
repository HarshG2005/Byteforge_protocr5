"""
NeuroNav Model Comparison Tool
Run multiple models side-by-side and compare their exploration behavior.
"""

import os
import sys
import json
import time
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import cv2
import numpy as np
import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO


# Add project root
sys.path.insert(0, str(Path(__file__).parent))
from config import ENV_CONFIGS, PATHS, DEFAULT_ENV
from wrappers import ExplorationRewardWrapper


class AgentRunner:
    """Runs an agent and captures frames + metrics."""
    
    def __init__(
        self,
        model_path: str,
        env_name: str,
        agent_name: str = "Agent",
        use_exploration: bool = True,
    ):
        self.model_path = model_path
        self.env_name = env_name
        self.agent_name = agent_name
        self.use_exploration = use_exploration
        
        self.env = None
        self.model = None
        self.current_frame = None
        self.metrics = {
            "step": 0,
            "episode": 0,
            "reward": 0.0,
            "episode_reward": 0.0,
            "coverage": 0.0,
        }
        
        self._running = False
        self._frame_queue = Queue(maxsize=2)
        
    def setup(self):
        """Initialize environment and model."""
        self.env = gym.make(self.env_name, render_mode="rgb_array")
        
        if self.use_exploration:
            self.env = ExplorationRewardWrapper(self.env)
        
        try:
            self.model = RecurrentPPO.load(self.model_path)
            print(f"✅ {self.agent_name}: Loaded RecurrentPPO from {self.model_path}")
        except:
            try:
                self.model = PPO.load(self.model_path)
                print(f"✅ {self.agent_name}: Loaded PPO from {self.model_path}")
            except Exception as e:
                print(f"⚠️ {self.agent_name}: Could not load model, using random policy")
                self.model = None

    
    def run_step(self, obs):
        """Run a single step and update metrics."""
        if self.model:
            action, _ = self.model.predict(obs, deterministic=True)
        else:
            action = self.env.action_space.sample()
        
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.metrics["step"] += 1
        self.metrics["reward"] = reward
        self.metrics["episode_reward"] += reward
        
        if self.use_exploration and "exploration" in info:
            self.metrics["coverage"] = info["exploration"].get("coverage", 0)
        
        # Capture frame
        frame = self.env.render()
        self.current_frame = frame
        
        if terminated or truncated:
            self.metrics["episode"] += 1
            self.metrics["episode_reward"] = 0.0
            obs, _ = self.env.reset()
        
        return obs
    
    def get_labeled_frame(self) -> np.ndarray:
        """Get current frame with agent name label."""
        if self.current_frame is None:
            return np.zeros((60, 80, 3), dtype=np.uint8)
        
        frame = self.current_frame.copy()
        
        # Add label
        cv2.putText(
            frame, self.agent_name,
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )
        
        # Add metrics
        metrics_text = f"Cov: {self.metrics['coverage']*100:.0f}% | Ep: {self.metrics['episode']}"
        cv2.putText(
            frame, metrics_text,
            (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (200, 200, 200), 1
        )
        
        return frame
    
    def cleanup(self):
        """Clean up resources."""
        if self.env:
            self.env.close()


def create_comparison_view(frames: list, layout: str = "horizontal") -> np.ndarray:
    """Combine multiple frames into a single comparison view."""
    
    if not frames:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Resize all frames to same height
    target_height = 400
    resized = []
    
    for frame in frames:
        if frame is None:
            frame = np.zeros((target_height, 300, 3), dtype=np.uint8)
        
        h, w = frame.shape[:2]
        scale = target_height / h
        new_w = int(w * scale)
        resized_frame = cv2.resize(frame, (new_w, target_height))
        resized.append(resized_frame)
    
    if layout == "horizontal":
        return np.hstack(resized)
    else:
        return np.vstack(resized)


def run_comparison(
    models: list,
    env_name: str = "MiniWorld-Maze-v0",
    output_dir: str = "temp",
    max_steps: int = 1000,
):
    """
    Run multiple models in parallel and generate comparison output.
    
    Args:
        models: List of (model_path, agent_name) tuples
        env_name: Environment to run
        output_dir: Directory for output files
        max_steps: Maximum steps to run
    """
    
    print("\n" + "="*60)
    print("🎮 NeuroNav Model Comparison")
    print("="*60 + "\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize agents
    agents = []
    for model_path, agent_name in models:
        agent = AgentRunner(
            model_path=model_path,
            env_name=env_name,
            agent_name=agent_name,
        )
        agent.setup()
        agents.append(agent)
    
    # Initialize observations
    observations = []
    for agent in agents:
        obs, _ = agent.env.reset()
        observations.append(obs)
    
    # Run comparison
    print(f"Running {len(agents)} agents for {max_steps} steps...")
    
    comparison_data = {
        "agents": [a.agent_name for a in agents],
        "metrics_history": {a.agent_name: [] for a in agents},
    }
    
    for step in range(max_steps):
        # Run all agents
        for i, agent in enumerate(agents):
            observations[i] = agent.run_step(observations[i])
        
        # Create comparison frame
        frames = [agent.get_labeled_frame() for agent in agents]
        comparison_frame = create_comparison_view(frames)
        
        # Save frame
        frame_path = os.path.join(output_dir, "comparison_feed.jpg")
        cv2.imwrite(frame_path, comparison_frame)
        
        # Save metrics
        metrics = {
            "step": step,
            "agents": {}
        }
        for agent in agents:
            metrics["agents"][agent.agent_name] = agent.metrics.copy()
            comparison_data["metrics_history"][agent.agent_name].append(
                agent.metrics.copy()
            )
        
        metrics_path = os.path.join(output_dir, "comparison_status.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        # Progress
        if (step + 1) % 100 == 0:
            print(f"Step {step + 1}/{max_steps}")
            for agent in agents:
                print(f"  {agent.agent_name}: Coverage={agent.metrics['coverage']*100:.1f}%")
        
        time.sleep(0.05)  # 20 FPS
    
    # Cleanup
    for agent in agents:
        agent.cleanup()
    
    # Save final data
    final_path = os.path.join(output_dir, "comparison_results.json")
    with open(final_path, "w") as f:
        json.dump(comparison_data, f, indent=2)
    
    print(f"\n✅ Comparison complete! Results saved to {output_dir}")


def find_models(models_dir: str = "models") -> list:
    """Find available trained models."""
    models = []
    
    for file in Path(models_dir).glob("*.zip"):
        models.append((str(file), file.stem))
    
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroNav Model Comparison")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Paths to models to compare"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="medium",
        help="Environment difficulty"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Steps to run per model"
    )
    
    args = parser.parse_args()
    
    # Find models
    if args.models:
        models = [(m, Path(m).stem) for m in args.models]
    else:
        models = find_models()
        if not models:
            print("No models found in ./models/")
            print("Creating comparison with random agents...")
            models = [
                ("random_1", "Random Agent 1"),
                ("random_2", "Random Agent 2"),
            ]
    
    # Get environment
    env_name = ENV_CONFIGS.get(args.env, ENV_CONFIGS[DEFAULT_ENV])["name"]
    
    # Run comparison
    run_comparison(
        models=models,
        env_name=env_name,
        max_steps=args.steps,
    )

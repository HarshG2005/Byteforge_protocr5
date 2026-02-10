"""
NeuroNav Configuration
Centralized configuration for environments, training, and hyperparameters.
"""

# --- ENVIRONMENT CONFIGURATIONS ---
ENV_CONFIGS = {
    "easy": {
        "name": "MiniWorld-OneRoom-v0",
        "description": "Simple single room with goal",
        "max_episode_steps": 100,
    },
    "medium": {
        "name": "MiniWorld-Maze-v0",
        "description": "Procedural maze navigation",
        "max_episode_steps": 300,
    },
    "hard": {
        "name": "MiniWorld-MazeS3-v0",
        "description": "Larger, more complex maze",
        "max_episode_steps": 500,
    },
    "hallway": {
        "name": "MiniWorld-Hallway-v0",
        "description": "Long corridor navigation",
        "max_episode_steps": 200,
    },
}

# Default environment for training
DEFAULT_ENV = "medium"  # MiniWorld-Maze-v0

# --- TRAINING CONFIGURATIONS ---
TRAINING_CONFIG = {
    # PPO Hyperparameters
    "learning_rate": 0.0003,
    "n_steps": 2048,           # Steps per rollout
    "batch_size": 64,
    "n_epochs": 10,            # Epochs per update
    "gamma": 0.99,             # Discount factor
    "gae_lambda": 0.95,        # GAE lambda
    "clip_range": 0.2,         # PPO clip range
    "ent_coef": 0.01,          # Entropy coefficient (encourages exploration)
    
    # Training duration
    "total_timesteps": 500_000,
    
    # Parallelization
    "n_envs": 4,               # Number of parallel environments
    
    # Checkpointing
    "save_freq": 10_000,       # Save every N steps (per env)
    "checkpoint_prefix": "neuronav_agent",
}

# --- EXPLORATION REWARD CONFIGURATIONS ---
EXPLORATION_CONFIG = {
    "enabled": True,
    "cell_size": 1.0,          # Grid cell size for discretization
    "exploration_bonus": 0.5,  # Reward for visiting new cell
    "coverage_bonus": 1.0,     # Bonus when reaching coverage thresholds
}

# --- PATHS ---
PATHS = {
    "models": "./models/",
    "logs": "./logs/",
    "tensorboard": "./tensorboard_logs/",
    "temp": "./temp/",
    "experiments": "./experiments/",
}

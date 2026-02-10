"""
Exploration Reward Wrapper
Adds intrinsic rewards for visiting new areas in the environment.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
from typing import Tuple, Dict, Any
from models.rnd_module import RNDModule


class ExplorationRewardWrapper(gym.Wrapper):
    """
    Gymnasium wrapper that adds exploration bonuses.
    
    The agent receives additional reward for visiting cells it hasn't
    been to before. This encourages systematic exploration of the
    environment rather than getting stuck in local optima.
    
    Args:
        env: The Gymnasium environment to wrap
        cell_size: Size of grid cells for discretizing position (default 1.0)
        exploration_bonus: Reward given for visiting a new cell (default 0.5)
        coverage_thresholds: List of (coverage%, bonus) tuples for milestone rewards
    """
    
    def __init__(
        self, 
        env: gym.Env, 
        cell_size: float = 1.0, 
        exploration_bonus: float = 0.5,
        coverage_thresholds: list = None
    ):
        super().__init__(env)
        self.cell_size = cell_size
        self.exploration_bonus = exploration_bonus
        self.coverage_thresholds = coverage_thresholds or [
            (0.25, 1.0),  # 25% coverage: +1.0 bonus
            (0.50, 2.0),  # 50% coverage: +2.0 bonus
            (0.75, 3.0),  # 75% coverage: +3.0 bonus
            (1.00, 5.0),  # 100% coverage: +5.0 bonus
        ]
        
        # --- RND Setup ---
        self.use_rnd = True
        self.rnd_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize RND module
        self.rnd = RNDModule(env.observation_space).to(self.rnd_device)
        self.rnd_optimizer = optim.Adam(self.rnd.predictor.parameters(), lr=0.0001)
        
        # Normalization tracking
        self.obs_rms = None # TODO: Implement running mean std if needed, for now raw pixels normalized to 0-1
        
        # Tracking state
        self.visited_cells = set()
        self.achieved_thresholds = set()
        self.trajectory = []
        self.total_intrinsic_reward = 0.0
        
        # Estimate total cells (will be refined during exploration)
        self.estimated_total_cells = 100  # Initial estimate
        
    def _discretize_position(self, position: np.ndarray) -> Tuple[int, int]:
        """Convert continuous position to discrete grid cell."""
        x, z = position[0], position[2]  # MiniWorld uses x, z for floor position
        cell_x = int(np.floor(x / self.cell_size))
        cell_z = int(np.floor(z / self.cell_size))
        return (cell_x, cell_z)
    
    def _get_coverage(self) -> float:
        """Calculate exploration coverage percentage."""
        if self.estimated_total_cells == 0:
            return 0.0
        return len(self.visited_cells) / self.estimated_total_cells
    
    def _check_coverage_milestones(self) -> float:
        """Check if any coverage milestones were reached, return bonus."""
        coverage = self._get_coverage()
        bonus = 0.0
        
        for threshold, reward in self.coverage_thresholds:
            if coverage >= threshold and threshold not in self.achieved_thresholds:
                bonus += reward
                self.achieved_thresholds.add(threshold)
                
        return bonus
    
    def step(self, action) -> Tuple[Any, float, bool, bool, Dict]:
        """Execute action and add exploration rewards."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Get current position
        try:
            position = self.env.unwrapped.agent.pos
            current_cell = self._discretize_position(position)
            
            # Track trajectory
            self.trajectory.append(position.copy())
            
            # Check if this is a new cell
            intrinsic_reward = 0.0
            if current_cell not in self.visited_cells:
                self.visited_cells.add(current_cell)
                intrinsic_reward += self.exploration_bonus
                
                # Update estimated total cells if we're exploring new territory
                self.estimated_total_cells = max(
                    self.estimated_total_cells,
                    len(self.visited_cells) * 2  # Assume we've seen ~50% at any time
                )
            
            # Check coverage milestones
            intrinsic_reward += self._check_coverage_milestones()
            
            # --- RND Intrinsic Reward ---
            if self.use_rnd:
                # Prepare observation
                # Obs is (H, W, C), need (1, C, H, W) and normalized
                obs_tensor = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(self.rnd_device)
                obs_tensor /= 255.0  # Normalize to [0, 1]
                
                # Compute reward (MSE)
                rnd_reward = self.rnd(obs_tensor).item()
                
                # Scale reward (RND reward can be small/large, usually needs normalization)
                # For prototype, we multiply by a factor to make it comparable to extrinsic
                rnd_reward *= 10.0 
                
                intrinsic_reward += rnd_reward
                
                # --- Online Update of Predictor ---
                # In a real setup, this is batched. Here we do it per step or skip steps.
                # Simple per-step update:
                self.rnd_optimizer.zero_grad()
                loss = self.rnd.get_predictor_loss(obs_tensor)
                loss.backward()
                self.rnd_optimizer.step()
            
            # Track total intrinsic reward
            self.total_intrinsic_reward += intrinsic_reward
            
            # Add intrinsic reward to extrinsic reward
            total_reward = reward + intrinsic_reward
            
            # Add exploration info to info dict
            info.update({
                "exploration": {
                    "visited_cells": len(self.visited_cells),
                    "coverage": self._get_coverage(),
                    "intrinsic_reward": intrinsic_reward,
                    "total_intrinsic_reward": self.total_intrinsic_reward,
                    "current_cell": current_cell,
                }
            })
            
        except AttributeError:
            # Fallback if agent.pos is not available
            total_reward = reward
            info["exploration"] = {"error": "Could not get agent position"}
        
        return obs, total_reward, terminated, truncated, info
    
    def reset(self, **kwargs) -> Tuple[Any, Dict]:
        """Reset environment and exploration tracking."""
        obs, info = self.env.reset(**kwargs)
        
        # Reset exploration state
        self.visited_cells = set()
        self.achieved_thresholds = set()
        self.trajectory = []
        self.total_intrinsic_reward = 0.0
        
        # Mark starting position as visited
        try:
            position = self.env.unwrapped.agent.pos
            start_cell = self._discretize_position(position)
            self.visited_cells.add(start_cell)
            self.trajectory.append(position.copy())
        except AttributeError:
            pass
        
        return obs, info
    
    def get_exploration_data(self) -> Dict:
        """Get exploration statistics for visualization."""
        return {
            "visited_cells": list(self.visited_cells),
            "trajectory": [pos.tolist() for pos in self.trajectory],
            "coverage": self._get_coverage(),
            "total_intrinsic_reward": self.total_intrinsic_reward,
            "milestones_achieved": list(self.achieved_thresholds),
        }

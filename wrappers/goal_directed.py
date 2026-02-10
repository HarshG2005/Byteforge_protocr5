"""
Goal-Directed Navigation Wrapper
Adds a target object and rewards the agent for approaching it.
"""

import gymnasium as gym
import numpy as np
from typing import Optional, Tuple


class GoalDirectedWrapper(gym.Wrapper):
    """
    Wrapper that adds goal-directed navigation rewards.
    
    The agent receives:
    - Dense reward based on distance to goal (closer = higher reward)
    - Large bonus for reaching the goal
    - Small penalty for time (encourage efficiency)
    
    Works in combination with ExplorationRewardWrapper:
    - Exploration rewards encourage discovering the map
    - Goal rewards encourage efficient navigation once goal is found
    """
    
    def __init__(
        self,
        env: gym.Env,
        goal_bonus: float = 10.0,
        distance_reward_scale: float = 0.1,
        time_penalty: float = -0.01,
        goal_threshold: float = 1.5,
    ):
        """
        Args:
            env: Base environment
            goal_bonus: Reward for reaching the goal
            distance_reward_scale: Scale for distance-based shaping reward
            time_penalty: Small penalty per step to encourage efficiency
            goal_threshold: Distance to goal to be considered "reached"
        """
        super().__init__(env)
        
        self.goal_bonus = goal_bonus
        self.distance_reward_scale = distance_reward_scale
        self.time_penalty = time_penalty
        self.goal_threshold = goal_threshold
        
        # Track previous distance for shaping reward
        self._prev_distance = None
        self._goal_reached = False
        self._steps_to_goal = 0
        self._total_steps = 0
        
    def _get_goal_position(self) -> Optional[np.ndarray]:
        """Get the goal position from the environment."""
        try:
            # MiniWorld environments have various goal entities
            unwrapped = self.env.unwrapped
            
            # Check for box entity (common goal)
            if hasattr(unwrapped, 'box') and unwrapped.box is not None:
                return np.array(unwrapped.box.pos)
            
            # Check for entities list
            if hasattr(unwrapped, 'entities'):
                for entity in unwrapped.entities:
                    if hasattr(entity, 'pos') and entity.__class__.__name__ == 'Box':
                        return np.array(entity.pos)
            
            # Fallback: return None if no goal found
            return None
            
        except Exception:
            return None
    
    def _get_agent_position(self) -> np.ndarray:
        """Get agent position."""
        return np.array(self.env.unwrapped.agent.pos)
    
    def _compute_distance(self) -> Optional[float]:
        """Compute distance from agent to goal."""
        goal_pos = self._get_goal_position()
        if goal_pos is None:
            return None
        
        agent_pos = self._get_agent_position()
        
        # 2D distance (ignore y/height)
        distance = np.sqrt(
            (agent_pos[0] - goal_pos[0])**2 + 
            (agent_pos[2] - goal_pos[2])**2
        )
        return distance
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self._total_steps += 1
        goal_reward = 0.0
        
        # Compute distance to goal
        current_distance = self._compute_distance()
        
        if current_distance is not None:
            # Shaping reward: positive for getting closer
            if self._prev_distance is not None:
                distance_delta = self._prev_distance - current_distance
                goal_reward += distance_delta * self.distance_reward_scale
            
            self._prev_distance = current_distance
            
            # Check if goal reached
            if current_distance < self.goal_threshold and not self._goal_reached:
                self._goal_reached = True
                self._steps_to_goal = self._total_steps
                goal_reward += self.goal_bonus
                info['goal_reached'] = True
                info['steps_to_goal'] = self._steps_to_goal
            
            # Add goal info
            info['distance_to_goal'] = current_distance
        
        # Time penalty (small)
        goal_reward += self.time_penalty
        
        # Add to info
        info['goal_reward'] = goal_reward
        info['goal_reached'] = self._goal_reached
        
        total_reward = reward + goal_reward
        
        return obs, total_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        self._prev_distance = self._compute_distance()
        self._goal_reached = False
        self._steps_to_goal = 0
        self._total_steps = 0
        
        info['distance_to_goal'] = self._prev_distance
        info['goal_reached'] = False
        
        return obs, info


class CurriculumWrapper(gym.Wrapper):
    """
    Wrapper that implements curriculum learning.
    
    Automatically progresses through difficulty levels based on performance:
    - Tracks success rate over recent episodes
    - Advances to harder environment when success rate exceeds threshold
    - Can optionally go back to easier level on prolonged failure
    """
    
    def __init__(
        self,
        env: gym.Env,
        difficulty_levels: list = None,
        success_threshold: float = 0.7,
        window_size: int = 20,
        auto_progress: bool = True,
    ):
        """
        Args:
            env: Base environment
            difficulty_levels: List of (env_name, description) tuples
            success_threshold: Success rate needed to advance
            window_size: Number of episodes to consider for success rate
            auto_progress: Whether to auto-advance difficulty
        """
        super().__init__(env)
        
        self.difficulty_levels = difficulty_levels or [
            ("MiniWorld-OneRoom-v0", "Easy - Single Room"),
            ("MiniWorld-Maze-v0", "Medium - Small Maze"),
            ("MiniWorld-MazeS3-v0", "Hard - Large Maze"),
        ]
        
        self.success_threshold = success_threshold
        self.window_size = window_size
        self.auto_progress = auto_progress
        
        self.current_level = 0
        self.episode_results = []  # List of bools (success/failure)
        self.total_episodes = 0
        self.level_history = []
        
    @property
    def current_difficulty(self) -> str:
        return self.difficulty_levels[self.current_level][0]
    
    @property
    def current_description(self) -> str:
        return self.difficulty_levels[self.current_level][1]
    
    def _compute_success_rate(self) -> float:
        """Compute success rate over recent episodes."""
        if not self.episode_results:
            return 0.0
        
        recent = self.episode_results[-self.window_size:]
        return sum(recent) / len(recent)
    
    def _should_advance(self) -> bool:
        """Check if we should advance to next level."""
        if not self.auto_progress:
            return False
        
        if self.current_level >= len(self.difficulty_levels) - 1:
            return False  # Already at max
        
        if len(self.episode_results) < self.window_size:
            return False  # Need more data
        
        return self._compute_success_rate() >= self.success_threshold
    
    def advance_level(self):
        """Manually advance to next difficulty level."""
        if self.current_level < len(self.difficulty_levels) - 1:
            self.current_level += 1
            self.episode_results = []  # Reset stats
            self.level_history.append({
                'level': self.current_level,
                'episode': self.total_episodes,
            })
            return True
        return False
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Add curriculum info
        info['curriculum'] = {
            'level': self.current_level,
            'difficulty': self.current_description,
            'success_rate': self._compute_success_rate(),
            'total_episodes': self.total_episodes,
        }
        
        # Track episode end
        if terminated or truncated:
            # Determine success (positive reward = success)
            success = reward > 0 or info.get('goal_reached', False)
            self.episode_results.append(success)
            self.total_episodes += 1
            
            # Check for level advancement
            if self._should_advance():
                self.advance_level()
                info['curriculum']['level_up'] = True
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        info['curriculum'] = {
            'level': self.current_level,
            'difficulty': self.current_description,
            'success_rate': self._compute_success_rate(),
            'total_episodes': self.total_episodes,
        }
        
        return obs, info
    
    def get_curriculum_stats(self) -> dict:
        """Get curriculum learning statistics."""
        return {
            'current_level': self.current_level,
            'current_difficulty': self.current_difficulty,
            'current_description': self.current_description,
            'success_rate': self._compute_success_rate(),
            'total_episodes': self.total_episodes,
            'level_history': self.level_history,
        }

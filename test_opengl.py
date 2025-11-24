
import gymnasium as gym
import miniworld
import traceback

try:
    print("Attempting to make MiniWorld environment...")
    env = gym.make("MiniWorld-OneRoom-v0", render_mode="rgb_array")
    print("Success!")
    env.close()
except Exception as e:
    print(f"Failed: {e}")
    traceback.print_exc()

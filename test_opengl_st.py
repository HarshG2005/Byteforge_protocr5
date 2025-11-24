
import streamlit as st
import gymnasium as gym
import miniworld
from stable_baselines3 import PPO
import pandas as pd
import os
import time
import glob
import cv2
import numpy as np
import traceback

st.title("OpenGL Test Auto-Run")

try:
    st.write("Attempting to make MiniWorld environment...")
    # Force immediate execution
    env = gym.make("MiniWorld-OneRoom-v0", render_mode="rgb_array")
    st.success("Success! Environment created.")
    env.close()
except Exception as e:
    st.error(f"Failed: {e}")
    st.code(traceback.format_exc())

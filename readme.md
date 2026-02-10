# NeuroNav 2.0: Autonomous 3D Navigation Agent

An intelligent 3D navigation agent that learns to explore and map unknown environments using **Recurrent Reinforcement Learning**, **Curiosity-Driven Exploration (RND)**, and **Real-Time 3D Reconstruction**.

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/NeuroNav.git
cd NeuroNav

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Train the agent
python train.py --env medium

# Launch the dashboard
streamlit run app.py
```

## 📂 Project Structure

```
NeuroNav/
├── config.py                    # Centralized configuration
├── train.py                     # Training script (parallel envs, resume support)
├── inference_engine.py          # Real-time inference with 3D mapping
├── app.py                       # Streamlit dashboard
├── compare_models.py            # Model comparison tool
├── callbacks/
│   └── dashboard_callback.py    # Live training visualization
├── wrappers/
│   └── exploration_reward.py    # RND intrinsic exploration rewards
├── models/
│   ├── rnd_module.py            # Random Network Distillation
│   ├── recurrent_agent.py       # RecurrentPPO (LSTM) agent
│   ├── activation_hook.py       # CNN activation capture
│   └── memory_extractor.py      # CNN+LSTM feature extractor
├── utils/
│   └── voxel_map.py             # 3D point cloud reconstruction
├── experiments/
│   ├── configs/                 # YAML experiment configs
│   └── run_experiment.py        # Experiment runner
└── requirements.txt
```

## 🎮 Training Options

```bash
# Basic training (Maze environment, 4 parallel envs)
python train.py

# Easy / Medium / Hard environments
python train.py --env easy
python train.py --env medium
python train.py --env hard

# With Recurrent PPO (LSTM memory)
python train.py --recurrent

# With RND Curiosity Exploration
python train.py --rnd

# Full Advanced Mode (Memory + Curiosity)
python train.py --recurrent --rnd --env hard

# Resume from a checkpoint
python train.py --resume models/neuronav_agent_160000_steps.zip

# Debug mode (single environment)
python train.py --single
```

## 🖥️ Dashboard Modes

| Mode | Description |
|------|-------------|
| 📡 **Live Camera Feed** | Watch the agent navigate in real-time |
| 🧠 **Brain Activity** | CNN activation heatmaps showing what the agent "sees" |
| 🧊 **3D Reconstruction** | Real-time voxel point cloud of the environment |
| 🗺️ **Exploration Map** | Heatmap and trajectory visualization |
| 📈 **Training Telemetry** | Live learning curves and reward metrics |

## 🧠 Key Features

- **Recurrent PPO (LSTM):** Temporal memory for partial observability
- **RND Exploration:** Curiosity-driven intrinsic motivation
- **3D Voxel Mapping:** Real-time spatial reconstruction from depth data
- **CNN Activation Maps:** Explainable AI visualization
- **Parallel Training:** 4x speedup with SubprocVecEnv
- **Resume Training:** Continue from any saved checkpoint
- **Live Dashboard:** Real-time training telemetry and video feed

## 📊 Tech Stack

| Component | Technology |
|-----------|------------|
| 3D Engine | MiniWorld (Gymnasium) |
| RL Algorithm | PPO / RecurrentPPO (Stable Baselines3) |
| Curiosity | Random Network Distillation (RND) |
| Neural Net | PyTorch (CNN + LSTM) |
| Dashboard | Streamlit + Plotly |
| 3D Mapping | Custom Voxel Engine |

## 📚 References

- Schulman et al. (2017) — *Proximal Policy Optimization Algorithms*
- Burda et al. (2019) — *Exploration by Random Network Distillation*, ICLR
- Raffin et al. (2021) — *Stable-Baselines3*, JMLR
- MiniWorld Team (2023) — *MiniWorld Environments*, NeurIPS
ByteForge: Autonomous 3D Agent Prototype

Code Red 3.0 Submission - Team ByteForge

This is the Round 1 Prototype for the ByteForge Autonomous Agent. It demonstrates a Reinforcement Learning (RL) pipeline connected to a live dashboard.

🛠️ Setup

Install dependencies:

pip install -r requirements.txt


🚀 How to Run

This prototype consists of two independent processes: the Training Engine and the Dashboard.

Start the Brain (Training):
Open a terminal and run:

python train.py


This starts the 3D simulation and PPO training loop. Logs are saved to ./logs and models to ./models.

Start the Interface (Dashboard):
Open a second terminal and run:

streamlit run app.py


This opens a web dashboard. Go to the "Live Camera Feed" tab and click INITIATE SEQUENCE to watch the agent navigate.

🧠 Tech Stack

Engine: MiniWorld (Gymnasium)

AI: Stable Baselines3 (PPO)

Interface: Streamlit (Python)
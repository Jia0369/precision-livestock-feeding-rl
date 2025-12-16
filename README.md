# 🐄 Precision Livestock Feeding Optimization using Reinforcement Learning

## Project Overview

This repository contains an academic project that applies **Deep Reinforcement Learning (DRL)** to solve a complex decision-making problem in **Precision Livestock Management (PLM)**.

The goal is to train an autonomous agent to optimize the feeding and watering schedule for cattle to maximize a long-term reward signal—a balance between animal welfare/productivity and resource cost—within a simulated environment.

### Project Context (Academic Assignment)

This project was developed as an assignment to demonstrate the fundamental principles of Reinforcement Learning, including custom environment design and agent implementation.

The simulation uses intentionally simplified physics and biology to focus on the performance and stability of the DRL algorithm. It serves as a proof-of-concept for applying RL in agricultural optimization problems.

---

## 🚀 Key Components

The project is structured around a custom Gym-compatible environment and a deep-learning agent implemented in Jupyter Notebooks.

### 1. Custom RL Environment

* **`rl_livestock_env.py`**: This file defines the custom simulation environment, built on the **Gymnasium (formerly OpenAI Gym)** standard.
    * **Observation Space (State):** A 7-dimensional continuous vector representing key factors like `[weight, age, welfare, recent_gain, temperature, lactation_stage, health]`.
    * **Action Space:** A multi-discrete space controlling the agent's decisions: **Feed Type** (e.g., grass, grain mix), **Feed Quantity**, and **Water Provision**.
    * **Reward Function:** A carefully crafted function that guides the agent to balance cow health, growth rate, and resource consumption cost. 

### 2. Training and Visualization

* **`01_DQN_Agent_Training.ipynb`**: This is the primary training notebook.
    * **Agent:** Implements a Deep Q-Network (DQN) or similar value-based ensemble RL algorithm.
    * **Training:** Contains the full training loop, including experience replay and $\epsilon$-greedy exploration, to train the agent to select the optimal actions for feed management.
    * **Output:** Includes plots to visualize the agent's learning progress (e.g., Rewards over Episodes).
* **`02_Simulation_Visualization.ipynb`**: This notebook provides a detailed visual output.
    * **PyGame Visualization:** Uses **PyGame** to render a graphical, step-by-step simulation of the cow and its environment state, allowing for clear observation of the agent's decision-making process.

---

## 🛠️ Reproducibility and Usage

To run this project locally, you would typically need a Python environment with the following libraries:

1.  **Gymnasium / OpenAI Gym** (for the environment framework)
2.  **PyTorch or TensorFlow** (for the Deep Q-Network)
3.  **NumPy** (for numerical operations)
4.  **PyGame** (for visualization)

**To re-run the training,** execute the cells in the **`01_DQN_Agent_Training.ipynb`** notebook.

---

## 🤝 Next Steps and Future Work

* Integration with real-world weather data and market pricing.
* Replacing the DQN agent with a more complex policy-based algorithm like PPO or SAC.
* Expanding the environment to support multiple agents and competitive learning.

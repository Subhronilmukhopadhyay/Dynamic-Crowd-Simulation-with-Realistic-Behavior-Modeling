# Dynamic Crowd Simulation with Realistic Behavior Modeling

This project presents a framework for simulating dynamic crowds with realistic behavior. The system uses a combination of a Graph Neural Network (GNN) + Transformer model to predict pedestrian trajectories and a Proximal Policy Optimization (PPO) agent to control an AI agent navigating through the crowd while respecting boundaries and obstacles.

## Table of Contents

- [Introduction](#introduction)
- [Dataset](#dataset)
- [Problem Statement](#problem-statement)
- [Approach Overview](#approach-overview)
- [Model Architecture](#model-architecture)
  - [GNN + Transformer for Trajectory Prediction](#gnn--transformer-for-trajectory-prediction)
  - [PPO for Agent Navigation](#ppo-for-agent-navigation)
- [Preprocessing](#preprocessing)
- [Training](#training)
- [Evaluation and Visualization](#evaluation-and-visualization)
  - [Results](#results)
- [Challenges and Solutions](#challenges-and-solutions)
- [Usage](#usage)
- [Dependencies](#dependencies)
- [Conclusion](#conclusion)

## Introduction

This project aims to create a realistic simulation of crowd behavior by modeling pedestrian trajectories and then using these predictions to inform the navigation of an autonomous agent. The system integrates two primary components:
1. **Trajectory Prediction:** A hybrid GNN+Transformer network estimates the positions of the pedestrians in each time window. It does not forecast future positions yet (see [Results](#results)).
2. **Reinforcement Learning:** A PPO agent is trained to navigate safely through the crowd, reaching designated destinations while avoiding obstacles.

## Dataset

The project uses the **ETH Walking Pedestrians (EWAP)** dataset. The dataset includes:
- **OBSMAT:** Contains pedestrian annotations with each line in the format:  
  `frame_number pedestrian_ID pos_x pos_z pos_y v_x v_z v_y`  
  *(Note: `pos_z` and `v_z` are not used.)*  
  Positions and velocities are in meters and are obtained by applying the provided homography matrix.
- **DESTINATIONS:** A file (`destinations.txt`) listing assumed destination points for pedestrians.
- **OBSTACLES:** An obstacle map (`map.png`) representing obstacles in the scene.  
  A homography matrix (`H.txt`) is used to convert between the map image and world coordinates.
- **GROUPS (Optional):** Contains IDs of pedestrians walking in groups (not used directly in this project).
- **LINK:** https://icu.ee.ethz.ch/research/datsets.html (BIWI Walking Pedestrians dataset)

## Problem Statement

The primary goal is to simulate a dynamic crowd and train an AI agent to navigate safely through it. The agent must:
- Predict and incorporate pedestrian trajectories,
- Avoid collisions with pedestrians and obstacles,
- Remain within the boundaries of the scene,
- Reach a specified destination.

## Approach Overview

The project is divided into the following main components:
1. **Data Preprocessing:** Extract and normalize pedestrian trajectories from OBSMAT, build spatial graphs, and generate sequence windows.
2. **Trajectory Prediction Model:** A hybrid model combining a GNN and a Transformer estimates pedestrian positions over a time window.
3. **Reinforcement Learning Agent:** A PPO agent uses the predicted pedestrian trajectories to learn a navigation policy.
4. **Integration and Visualization:** The trained model is integrated with a simulation environment and overlaid on video (e.g., `seq_eth.avi`) for visual validation.

## Model Architecture

### GNN + Transformer for Trajectory Prediction

- **GNN Module:**  
  Uses Graph Convolutional Networks (GCNConv layers) to capture spatial relationships between pedestrians. Each node represents a pedestrian, and every pedestrian in a frame is connected to all the others. A skip connection keeps each pedestrian's own features, which the graph layers would otherwise average out.
  
- **Transformer Module:**  
  Processes the sequence of spatial features (one per time step) using self-attention. This captures the temporal evolution of the crowd.

- **Output:**  
  The combined model outputs pedestrian positions and velocities for the same time window it is given.

### PPO for Agent Navigation

- **State:**  
  The agent observes its own 2D position, the vector to its goal, and the direction, closeness and velocity of the 6 nearest pedestrians within 5 m (as output by the GNN+Transformer).
  
- **Action:**  
  A continuous 2D velocity command. One step is 0.4 s and moves the agent at most 0.7 m, a brisk walking speed.

- **Reward Function:**  
  Each step, the reward adds up:
  - **Progress:** The metres gained towards the goal (negative when moving away), minus 0.05 per step.
  - **Collision Penalty:** -6 for each pedestrian closer than 0.5 m.
  - **Wall and Boundary Penalties:** -0.5 for walking into a wall and -0.5 for being outside the allowed area. Walls also block the agent.
  - **Goal Bonus:** +10 for coming within 1 m of the goal, which ends the episode.
  
- **Training:**  
  The PPO agent is trained to maximize cumulative reward over episodes.

## Preprocessing

- **Data Loading:**  
  The OBSMAT file is read and relevant columns (frame, pedestrian_ID, pos_x, pos_y, etc.) are extracted and normalized.
  
- **Trajectory Extraction:**  
  Data is grouped by agent and segmented into fixed-length windows.
  
- **Graph Construction:**  
  For each frame, spatial graphs are built where nodes represent pedestrians and every pair of pedestrians is connected.

## Training

- **Trajectory Model Training:**  
  The GNN+Transformer model is trained to reproduce the pedestrian trajectories in each window, and is evaluated with metrics like Average Displacement Error (ADE) and Final Displacement Error (FDE).

- **PPO Agent Training:**  
  The environment is wrapped (with DummyVecEnv and VecNormalize, which normalizes only the rewards), and the PPO agent is trained on the first 80% of the recording.  
  Training metrics (e.g., success rate, mean reward, value loss) are monitored via Stable-Baselines3 logging.

## Evaluation and Visualization

- **Quantitative Evaluation:**  
  The PPO agent is evaluated on the last 20% of the recording by how often it reaches its goal and how often it bumps into a real (annotated) pedestrian. A walker that goes straight to the goal is the reference.
  
- **Video Overlay:**  
  The agent, its path, the goal and the pedestrians are drawn on the original video (`seq_eth.avi`). In each run the agent crosses the frame from one end to the other. The notebook saves the result as `simulation_overlay.mp4`.
  
- **Mapping Check:**  
  `H.txt` maps image points, stored as (row, column), to world coordinates. Drawing on the video therefore uses the inverse of the matrix and swaps the result to (x, y). The notebook checks this by circling the annotated pedestrians on a video frame.

### Results

500 runs per row, on the part of the recording the PPO agent was not trained on:

| Start | Policy | Reached goal | Bumped into someone | Touched a wall |
|---|---|---|---|---|
| Random | **Trained agent** | 99.6% | 17.0% | 6.0% |
| Random | Straight line | 100% | 31.2% | 0% |
| Random | Random moves | 0.8% | 58.8% | 16.0% |
| Centre | **Trained agent** | 100% | 9.0% | 5.6% |
| Centre | Straight line | 100% | 20.2% | 0% |
| Centre | Random moves | 1.4% | 45.4% | 1.2% |

Goals are easy to reach in this scene, so the success rate alone says little. What the agent learned is to avoid people: it bumps into someone about half as often as the straight-line walker.

**Limitations**
- The GNN+Transformer reproduces the positions it is given, to within 0.10 m on average. It does not forecast future positions, and it was trained on the whole recording.
- The obstacle map only marks walls, so the agent may walk over the snow that real pedestrians avoid.

## Challenges and Solutions

1. **Mapping World Coordinates:**  
   - **Problem:** The homography matrix did not correctly map world coordinates to pixel coordinates, so dots did not appear on the video.  
   - **Solution:** The matrix maps image to world, but was used the other way round. Using its inverse, and swapping (row, column) to (x, y), puts the dots on the pedestrians.

2. **Reward Function Design:**  
   - **Problem:** Rewarding the agent for staying inside the allowed area gave good scores, but it rarely reached its goal, which it could not observe.  
   - **Solution:** Added the goal to the observation, rewarded progress towards it, and measured success rate instead of only mean reward.

3. **Handling Variable Numbers of Pedestrians:**  
   - **Problem:** The number of agents varied between frames, complicating input for the network.  
   - **Solution:** Fixed the observation space by padding or truncating to a fixed number (`max_agents`).

## Usage

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Subhronilmukhopadhyay/Dynamic-Crowd-Simulation-with-Realistic-Behavior-Modeling.git
   cd Dynamic-Crowd-Simulation-with-Realistic-Behavior-Modeling
   ```

## Dependencies

1. **Python 3.7+:**  
   - **Requirement:** Core programming language used for the project.  
   - **Installation:** Ensure Python 3.7 or higher is installed.

2. **PyTorch & PyTorch Geometric:**  
   - **Requirement:** For deep learning model implementation (GNN+Transformer).  
   - **Installation:** Install via pip (refer to `requirements.txt` for version specifics).

3. **Stable-Baselines3:**  
   - **Requirement:** Provides PPO and other RL algorithms for training the navigation agent.  
   - **Installation:** Available via pip.

4. **OpenCV:**  
   - **Requirement:** For video processing and overlaying simulation results on video frames.  
   - **Installation:** Install using pip or conda.

5. **Gym, NumPy, & Matplotlib:**  
   - **Requirement:** Gym for the RL environment framework; NumPy for numerical computations; Matplotlib for visualization.  
   - **Installation:** Install via pip.

## Conclusion

1. **Integrated Deep Learning and RL:**  
   - **Achievement:** Combined a GNN+Transformer model for pedestrian trajectory prediction with a PPO agent for navigation.  
   - **Impact:** The agent reaches its goal in over 99% of test runs and bumps into pedestrians about half as often as a straight-line walker.

2. **Simulation and Visualization:**  
   - **Achievement:** Developed a system to map world coordinates to video pixel space via homography, so that agent behavior can be overlaid on the recorded video.  
   - **Impact:** Provided clear visual validation of the simulation and navigation performance.

3. **Robust and Extensible Framework:**  
   - **Achievement:** Designed a modular framework capable of handling dynamic crowds, variable pedestrian counts, and obstacle-aware navigation.  
   - **Impact:** The framework can be extended to incorporate multi-agent coordination and further research in crowd dynamics.


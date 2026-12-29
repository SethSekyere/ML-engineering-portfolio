# LunaPilot — Deep Reinforcement Learning for Autonomous Lunar Landing

**Learning to navigate, control, and land through deep reinforcement learning.**

LunaPilot is a Deep Reinforcement Learning project that implements a **Deep Q-Network (DQN)** agent to learn autonomous spacecraft landing in the [Gymnasium LunarLander-v3 environment](https://gymnasium.farama.org/environments/box2d/lunar_lander/).

Using TensorFlow and neural networks, the agent learns to control a simulated lunar lander by interacting with its environment, collecting experiences, and optimizing its action-value estimates over successive training episodes.

The objective is to develop a policy that enables the lander to reach the designated landing area, maintain a stable orientation, manage its descent, and achieve a safe landing.

---

## Project Overview

Traditional control systems rely on predefined rules or manually engineered strategies. Reinforcement learning takes a different approach: an agent learns how to make decisions by interacting with an environment and receiving feedback in the form of rewards.

LunaPilot applies this approach through Deep Q-Learning. The agent observes the lander's physical state, selects an action, receives a reward, and uses the resulting experience to improve its future decisions.

The implementation combines a primary Q-Network, a Target Q-Network, and an experience replay mechanism to improve learning stability.

## Key Features

- **Deep Q-Learning (DQN):** Uses neural networks to approximate action-value functions in a continuous observation space.
- **Experience Replay:** Stores and randomly samples previous transitions to reduce correlations between consecutive training experiences.
- **Target Network:** Uses a separate network and soft updates to stabilize Bellman target calculations.
- **Epsilon-Greedy Exploration:** Balances random exploration with actions selected using learned Q-values.
- **TensorFlow Optimization:** Uses automatic differentiation, gradient-based optimization, and the Adam optimizer.
- **Training Monitoring:** Tracks episode rewards and rolling average performance throughout training.
- **Agent Evaluation:** Generates a video of the trained agent interacting with the Lunar Lander environment.

## Reinforcement Learning Environment

LunaPilot uses the `LunarLander-v3` environment from Gymnasium.

The environment provides an eight-dimensional observation vector describing the lander's physical state:

| State Variable | Description |
|---|---|
| Position $(x,y)$ | Horizontal and vertical position |
| Velocity $(\dot{x},\dot{y})$ | Horizontal and vertical velocity |
| Angle $\theta$ | Lander orientation |
| Angular velocity $\dot{\theta}$ | Rate of rotation |
| Leg contacts $(l,r)$ | Boolean indicators for landing-leg ground contact |

The agent has four discrete actions available:

| Action | Value | Description |
|---|---:|---|
| Do nothing | 0 | Keep all engines inactive |
| Fire right engine | 1 | Activate the right orientation-control engine |
| Fire main engine | 2 | Activate the main engine |
| Fire left engine | 3 | Activate the left orientation-control engine |

The environment provides rewards based on factors such as landing position, velocity, orientation, ground contact, engine usage, and the terminal outcome.

A commonly used benchmark for solving the environment is an average reward of **200 points or higher over 100 consecutive episodes**.

## DQN Architecture

LunaPilot uses two neural networks with identical architectures:

1. **Primary Q-Network:** Estimates the expected action value for each available action and is optimized during training.
2. **Target Q-Network:** Generates more stable target values for calculating the DQN loss.

Both networks use the following architecture:

| Layer | Configuration |
|---|---|
| Input | 8 observation features |
| Hidden Layer 1 | 64 units, ReLU activation |
| Hidden Layer 2 | 64 units, ReLU activation |
| Output | 4 action values, linear activation |

The primary network approximates the action-value function:

$$
Q(s,a;\mathbf{w}) \approx Q^*(s,a)
$$

where $s$ represents the current state, $a$ represents an available action, and $\mathbf{w}$ represents the network's trainable weights.

### Learning Process

The agent learns through repeated interaction with the environment:

1. Observe the current environment state.
2. Select an action using an epsilon-greedy policy.
3. Execute the action and receive a reward and next state.
4. Store the transition in the experience replay buffer.
5. Randomly sample a mini-batch of previous experiences.
6. Calculate Bellman target values using the Target Q-Network.
7. Calculate the Mean Squared Error (MSE) loss.
8. Update the primary Q-Network using gradient-based optimization.
9. Apply a soft update to the Target Q-Network.
10. Repeat until the episode ends and continue training.

The Bellman target for each transition is:

$$
y_j =
\begin{cases}
R_j & \text{if the transition is terminal}\\
R_j + \gamma \max_{a'}\hat{Q}(s'_j,a';\mathbf{w}^-) & \text{otherwise}
\end{cases}
$$

The network is optimized by minimizing the Mean Squared Error between its predicted Q-values and the corresponding target values.

LunaPilot distinguishes between Gymnasium's `terminated` and `truncated` flags. True terminal states prevent further bootstrapping, while time-limit truncations are handled separately.

## Training Configuration

The following hyperparameters define the training configuration:

| Parameter | Value | Description |
|---|---:|---|
| Replay Buffer Capacity | 100,000 | Maximum number of stored experiences |
| Mini-batch Size | 64 | Number of experiences sampled per update |
| Discount Factor ($\gamma$) | 0.995 | Determines the importance of future rewards |
| Learning Rate ($\alpha$) | 0.001 | Adam optimizer learning rate |
| Soft Update Factor ($\tau$) | 0.001 | Target-network update coefficient |
| Exploration Decay | 0.995 | Epsilon decay rate |
| Minimum Exploration Rate | 0.01 | Minimum epsilon value |
| Learning Update Frequency | 4 steps | Frequency of learning updates |
| Maximum Training Episodes | 2,000 | Maximum number of training episodes |
| Maximum Timesteps per Episode | 1,000 | Maximum environment steps per episode |

Training monitors the average reward over the most recent 100 episodes. The training loop stops when the average reward reaches or exceeds 200 points after at least 100 episodes.

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Reinforcement Learning Environment:** Gymnasium
- **Numerical Computing:** NumPy
- **Data Visualization:** Matplotlib, Pandas
- **Video Generation:** ImageIO
- **Development Environment:** Jupyter Notebook / Google Colab

## Project Structure

```text
06-LunaPilot/
│
├── images/
│   ├── lunar_lander.gif
│   └── deep_q_algorithm.png
│
├── videos/
│   └── lunapilot_evaluation.mp4
│
├── requirements.txt
├── utils.py
└── [LunaPilot notebook]
```

The notebook contains the environment setup, DQN implementation, training procedure, and agent evaluation. The `utils.py` module provides supporting functions for experience sampling, action selection, target-network updates, training visualization, and video generation.

The model is saved as `lunapilot_model.keras` when the training loop reaches the configured performance threshold.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/SethSekyere/ML-engineering-portfolio.git
```

### 2. Navigate to the Project Directory

```bash
cd ML-engineering-portfolio/projects/06-LunaPilot
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook

Open the LunaPilot notebook using Jupyter Notebook or Google Colab.

Execute the notebook cells sequentially to:

- Initialize the Gymnasium environment.
- Configure the DQN architecture.
- Train the reinforcement learning agent.
- Monitor training performance.
- Generate and visualize an evaluation video.

**Note:** The project requires the Gymnasium Box2D environment dependencies. Refer to the [Gymnasium installation documentation](https://gymnasium.farama.org/introduction/installation/) if additional environment setup is required.

## Expected Outputs

After a successful training run, the project produces:

- **Trained Model:** `lunapilot_model.keras`, containing the trained primary Q-Network.
- **Training History:** Episode rewards recorded throughout the training process.
- **Training Visualization:** A plot of episode rewards and rolling average performance.
- **Evaluation Video:** `videos/lunapilot_evaluation.mp4`, showing the trained agent interacting with the environment.

The evaluation video provides a visual assessment of the learned landing policy under a simulated initial condition.

## Learning Outcomes

This project provides practical experience with:

- Implementing Deep Q-Learning using TensorFlow and Keras.
- Designing neural networks for action-value approximation.
- Applying experience replay to reinforcement learning.
- Implementing target networks and soft weight updates.
- Using epsilon-greedy exploration strategies.
- Computing Bellman targets and Mean Squared Error loss.
- Building custom training loops with TensorFlow's `GradientTape` and `tf.function`.
- Working with Gymnasium's reinforcement learning environment API.
- Evaluating learned policies through training metrics and simulation video.

## References

1. Mnih, V., et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature, 518*, 529–533.
2. Mnih, V., et al. (2013). [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602). arXiv:1312.5602.
3. [Gymnasium — Lunar Lander Documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/).
4. [TensorFlow Documentation](https://www.tensorflow.org/guide/).

---

## Author

**Seth Sekyere**

Machine Learning | MLOps | Deep Learning | Reinforcement Learning

[GitHub](https://github.com/SethSekyere)

---

*LunaPilot — Learning to navigate, control, and land through deep reinforcement learning.*

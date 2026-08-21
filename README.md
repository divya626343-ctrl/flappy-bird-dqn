# flappy-bird-dqn
Deep Q-Network (DQN) agent trained to play Flappy Bird using reinforcement learning.
## Overview

This project implements a Deep Q-Network (DQN) to train an agent to play Flappy Bird using reinforcement learning. The agent learns optimal actions through interaction with the environment and reward-based feedback.

---

## Features

* Deep Q-Network (DQN)
* Experience Replay
* Target Network updates
* Epsilon-greedy exploration strategy
* Configurable hyperparameters using YAML
* Model saving and performance logging

---
#Requirement
Python 3.10 or 3.11 (>3.9, <3.12)

## Project Structure

```
flappy-bird-dqn/
│
├── agent.py
├── dqn.py
├── experience_replay.py
├── parameter.yaml
│
├── runs/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository:

```
git clone https://github.com/divya626343-ctrl/flappy-bird-dqn.git
cd flappy-bird-dqn
```

Install dependencies:



```
create a virtual environment
python -m venv venv
pip install -r requirements.txt
```

---

## Usage

Train the model:

```
python agent.py flappybirdv0 --train
```

Run the trained model:

```
python agent.py flappybirdv0
```

---

## Hyperparameters

Hyperparameters are defined in `parameter.yaml`.

Example:

```
alpha: 0.001
gamma: 0.99
epsilon_initial: 1
epsilon_final: 0.05
epsilon_decay: 0.9995
batch_size: 32
replay_memory_size: 100000
```

---

## Results

Add your training results here:

* Best Reward:6.100000098347664 
* Episodes Trained: 9114

---

## Future Improvements

* Implement Double DQN
* Add prioritized experience replay
* Improve reward shaping
* Add training visualization
* Hyperparameter tuning

---

## License

This project is licensed under the MIT License.

---

## Author

DIVYA GUPTA
https://github.com/divya626343-ctrl

import argparse
from pickletools import optimize
import random
import os

import flappy_bird_gymnasium
import gymnasium as gym
import torch
from dqn import DQN
from experience_replay import replay_memory
import itertools
import yaml
import torch
import torch.nn as nn 
import torch.optim as optim


RUNS_DIR = "runs"
if not os.path.exists(RUNS_DIR):
    os.makedirs(RUNS_DIR)


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


class Agent:
    def __init__(self, para_sets):

        self.para_sets = para_sets

        with open("parameter.yaml", "r") as f:
            all_parameter_set = yaml.safe_load(f)
            params = all_parameter_set[para_sets]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon_intial = params["epsilon_intial"]
        self.epsilon_final = params["epsilon_final"]
        self.epsilon_decay = params["epsilon_decay"]
        self.batch_size = params["batch_size"]
        self.network_update_freq = params["network_update_freq"]
        self.reward_threshold = params["reward_threshold"]
        self.replay_memory_size = params["replay_memory_size"]
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.para_sets}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.para_sets}.pth")
        


        self.loss_fn = nn.MSELoss()
        self.optimizer = None


    def run(self, is_training = True, render = False):
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)


        num_state = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_net = DQN(num_state, num_actions).to(device)



        if is_training:
            memory = replay_memory(maxlen = self.replay_memory_size)
            epsilon= self.epsilon_intial
            self.optimizer = optim.Adam(policy_net.parameters(), lr = self.alpha)

            target_net = DQN(num_state, num_actions).to(device)
            target_net.load_state_dict(policy_net.state_dict())
            setps = 0

            best_reward = float("-inf")

        else:
            policy_net.load_state_dict(torch.load(self.MODEL_FILE, map_location = device))
            policy_net.eval()

        for episode in itertools.count():
            state, _ = env.reset()
            terminated = False
            episode_reward =0
            state = torch.tensor(state, dtype = torch.float32).to(device)

            while (not terminated and episode_reward < self.reward_threshold):

                #for action selection , we use epsilon-greedy strategy
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample() #exploration
                    action = torch.tensor(action, dtype = torch.long).to(device)

                else:
                    with torch.no_grad():
                     action = policy_net(state.unsqueeze(0)).squeeze(0).argmax() #exoloitation

                    
                # Processing:
                next_state, reward, terminated, _, _ = env.step(action)

                next_state = torch.tensor(next_state, dtype = torch.float32).to(device)
                reward = torch.tensor(reward, dtype = torch.float32).to(device)


                if is_training:
                    memory.append((state, action, next_state, reward, terminated))
                    setps += 1


                state = next_state
                episode_reward += reward.item()
                
            print(f"Episode: {episode}, Reward: {episode_reward}")
            
            #update the epsilon value
            if is_training:
                epsilon = max(self.epsilon_final, epsilon * self.epsilon_decay)
                if episode_reward > best_reward:
                    log_msg = f"New best reward: {episode_reward} at episode {episode}"
                    print(log_msg)

                    with open(self.LOG_FILE, "a") as log_file:
                        log_file.write(log_msg + "\n")

                    torch.save(policy_net.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward

            if is_training and memory.len() >= self.batch_size:
               batch = memory.sample(self.batch_size)

               self.optimize(policy_net, target_net, batch)

               if setps > self.network_update_freq:
                   target_net.load_state_dict(policy_net.state_dict())
                   setps = 0

          # env.close()

    def optimize(self, policy_net, target_net, batch):

        #get the batch data
        state, action, next_state, reward, terminated = zip(*batch)
        state = torch.stack(state)
        action = torch.stack(action)
        next_state = torch.stack(next_state)
        reward = torch.stack(reward)
        terminated = torch.tensor(terminated, dtype = torch.float32).to(device)

        #compute the current q values
        current_q = policy_net(state).gather(dim = 1, index = action.unsqueeze(1)).squeeze(1)

        #compute the target q values
        with torch.no_grad():
            next_q = target_net(next_state).max(dim = 1)[0]
            target_q = reward + (1 - terminated) * self.gamma * next_q

        #compute the loss
        loss = self.loss_fn(current_q, target_q)

        #optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "train or test the model")
    parser.add_argument('hyperparameters', help ="")
    parser.add_argument('--train', help ="training mode", action='store_true')
    args = parser.parse_args()

    dql = Agent(args.hyperparameters)
    if args.train:
        dql.run(is_training = True, render = False)
    else:
        dql.run(is_training = False, render = True)
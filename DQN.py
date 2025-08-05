import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import cv2
import numpy as np 
import random

class QValueCNN(nn.Module):
    def __init__(self, action_size):
        super (QValueCNN, self).__init__()

        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, action_size)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
class DQN:
    def __init__(self, replay_memory_capacity=10000, batch_size=32, update_steps=1000):
        self.replay_memory_capacity = replay_memory_capacity
        self.batch_size = batch_size
        self.update_steps = update_steps

        self.replay_memory = []
        self.q_network = QValueCNN(action_size=4)
        self.target_network = QValueCNN(action_size=4)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.0001)
        self.loss_fn = nn.SmoothL1Loss()

    def store_transition(self, state, action, reward, next_state, done):
        if len(self.replay_memory) >= self.replay_memory_capacity:
            self.replay_memory.pop(0)
        self.replay_memory.append((state, action, reward, next_state, done))

    def sample_batch(self):
        if len(self.replay_memory) < self.batch_size:
            return None
        batch = random.sample(self.replay_memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (torch.stack(states), torch.tensor(actions), torch.tensor(rewards, dtype=torch.float32),
                torch.stack(next_states), torch.tensor(dones, dtype=torch.float32))

    def select_action(self, state, epsilon):
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, 4, (1,)).item()
        with torch.no_grad():
            state = state.unsqueeze(0)
            q_values = self.q_network(state)
            return q_values.argmax().item()
        
    def preprocess_state(self, state):
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # (1, H, W)
        return state
    
    def update(self):
        batch = self.sample_batch()
        if batch is None:
            return
        states, actions, rewards, next_states, dones = batch
        states = states.float() / 255.0
        next_states = next_states.float() / 255.0
        q_values = self.q_network(states)
        next_q_values = self.target_network(next_states).detach()
        target_q_values = rewards + (1 -dones) * 0.99 * next_q_values.max(dim=1)[0]
        target_q_values = target_q_values.detach()
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def train(self, num_episodes, env, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.999, target_update_freq=1000):
        step_count = 0
        epsilon = epsilon_start

        for ep in range(num_episodes):
            state = self.preprocess_state(env.reset())
            done = False
            total_reward = 0

            while not done:
                step_count += 1

                if np.random.rand() < epsilon:
                    action = np.random.randint(0, 4)
                else:
                    with torch.no_grad():
                        q_values = self.q_network(state.unsqueeze(0) / 255.0)
                        action = q_values.argmax().item()

                next_state, reward, done, _ = env.step(action)
                next_state = self.preprocess_state(next_state)
                self.store_transition(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

                # Start learning after warm-up
                if len(self.replay_memory) >= self.batch_size and len(self.replay_memory) >= 1000:
                    self.update()

                # Update target network
                if step_count % target_update_freq == 0:
                    self.update_target_network()

                # Decay epsilon per step
                epsilon = max(epsilon_end, epsilon * epsilon_decay)

            print(f"Episode {ep+1}, Reward: {total_reward}, Epsilon: {epsilon:.3f}")

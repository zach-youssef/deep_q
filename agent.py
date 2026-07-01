import gymnasium as gym
import numpy as np
import torch
from networks import *

# This assumes use of gym vector environments
class AtariAgent:
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e4):
        self.action_count = action_count
        self.epsilon = epsilon
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.optimizer = None
        self.steps_since_target_update = 0

    def q_network(self):
        # To be implemented by base class
        # Returns the network used to select actions
        pass

    def sync_target(self):
        # To be implemented by the base class
        # Resets the target network to match the main one
        pass

    def add_sample(self, sample):
        # To be implemented by the base class
        # Adds the given sample to replay memory
        pass

    def sample_replay(self, minibatch_size=32):
        # To be implemented by the base class
        # Returns a minibatch of samples from replay memory
        pass

    def target_val(self, s_prime):
        # To be implemented by the base class
        # Returns the target value used in the update step
        pass

    def init_optim(self):
        # To be called by base class after constructing its network
        # TODO double check hyperparams
        self.optimizer = torch.optim.RMSprop(self.q_network().parameters(), lr=0.0025, momentum=0.95, differentiable=True)

    def get_action(self, obs):
        # For each state in the observation, use the online Q network to execute the epsilon-greedy policy
        return np.array([np.random.randint(self.action_count) 
                         if np.random.rand() < self.epsilon 
                         else torch.argmax(self.q_network()(s))
                         for s in obs])

    def update(self, obs, action, reward, terminated, next_obs):
        # Add observations to replay memory
        for s, a, r, s_prime, term in zip(obs, action, reward, next_obs, terminated):
            self.add_sample((s, a, r, None if term else s_prime))

        # Sample minibatch of experiences
        samples = self.sample_replay()

        # Backpropogate Mean Squared TD Error
        mse = 0
        for (s, a, r, s_prime) in samples:
            target = r + (0 if s_prime == None else self.gamma * self.target_val(s_prime))
            loss = target - self.q_network()(s)[a]
            mse += loss * loss
        mse = mse / len(samples)
        mse.backward()

        # Perform RMSProp update
        self.optimizer.step()

        # (Maybe) update target network
        self.steps_since_target_update += 1
        if self.steps_since_target_update >= self.target_update_freq:
            self.sync_target()
            self.steps_since_target_update = 0

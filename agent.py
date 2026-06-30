import gymnasium as gym
import numpy as np
import torch
from networks import *

# This assumes use of gym vector environments
class AtariAgent:
    def __init__(self, action_count):
        self.action_count = action_count

    def online_network(self):
        # To be implemented by base class
        pass

    def target_network(self):
        # To be implemented by base class
        pass

    def get_action(self, obs):
        # For each game in the observation, choose the action that maximizes Q
        return np.array([torch.argmax(self.online_network()(s)).item() for s in obs])

    def update(self, obs, action, reward, terminated, next_obs):
        # TODO: Add observations to replay memory
        # TODO: Sample replay
        # TODO: Perform update
        pass

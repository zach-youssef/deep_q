import gymnasium as gym
import numpy as np
import torch
from networks import *
from collections import deque
from random import sample
from replay import *

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Base/abstract agent for playing atari games using various
# deep q based reinforcement learning techniques
# This assumes use of gym vector environments
# The dueling architecture uses the hperparameters from the DDQN paper,
# which uses the hyperparameters from the original DQN paper.
# From the DQN paper suplements:
# "The values of all the hyperparameters were selected by performing an informal search on the games Pong, 
# Breakout, Seaquest, Space Invaders and Beam Rider"
class AtariAgent:
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e3):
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

    def init_optim(self, lr=0.0025):
        # To be called by base class after constructing its network
        # TODO double check hyperparams
        self.optimizer = torch.optim.RMSprop(self.q_network().parameters(), lr=lr, momentum=0.95)

    def get_action(self, obs):
        # For each state in the observation, use the online Q network to execute the epsilon-greedy policy
        return np.array([np.random.randint(self.action_count) 
                        if np.random.rand() < self.epsilon 
                        else torch.argmax(self.q_network()(s)[0]).cpu()
                        for s in obs])

    def calc_loss(self, s, a, r, s_prime):
        target = torch.tensor(r, dtype=torch.float32, device=DEVICE) + (0.0 if s_prime == None else self.gamma * self.target_val(s_prime))
        current = self.q_network()(s)[0, a]
        return target.detach() - current


    def update(self, obs, action, reward, terminated, next_obs):
        # Add observations to replay memory
        for s, a, r, s_prime, term in zip(obs, action, reward, next_obs, terminated):
            self.add_sample((s, a, r, None if term else s_prime))

        # Sample minibatch of experiences
        samples = self.sample_replay(minibatch_size=32)

        # If we have insufficient samples, wait to update until we do
        if len(samples) == 0:
            return

        # Backpropogate Average Mean Squared TD Error
        mse = 0
        for (s, a, r, s_prime) in samples:
            loss = self.calc_loss(s, a, r, s_prime)
            mse = mse + (loss * loss)
        mse = mse
        print(f"MSE: {mse}")

        self.optimizer.zero_grad()
        mse.backward()

        self.maybe_clip_gradients()

        self.optimizer.step()

        # (Maybe) update target network
        self.steps_since_target_update += 1
        if self.steps_since_target_update >= self.target_update_freq:
            self.sync_target()
            self.steps_since_target_update = 0
    
    def label(self):
        return ""

    def maybe_clip_gradients(self):
        # If the agent requires it, it can implement this function to apply
        # gradient clipping
        pass

# Agent following original Deep-Q implementation
class DQNAgent(AtariAgent):
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e3):
        super(DQNAgent, self).__init__(action_count, epsilon=epsilon, gamma=gamma, target_update_freq=target_update_freq)

        self.action_network = QNetwork(action_count).to(DEVICE)
        self.target_network = QNetwork(action_count).to(DEVICE)
        self.sync_target()
        self.init_optim()

        self.replay = ExperienceReplay()

    def q_network(self):
        return self.action_network

    def sync_target(self):
        self.target_network.load_state_dict(self.action_network.state_dict())
        for param in self.target_network.parameters():
            param.requires_grad = False

    def add_sample(self, sample):
        # Adds the given sample to replay memory
        self.replay.add_sample(sample)

    def sample_replay(self, minibatch_size=32):
        # Returns a minibatch of samples from replay memory
        return self.replay.sample_replay(minibatch_size=minibatch_size)

    def target_val(self, s_prime):
        # Returns the target value used in the update step
        #s_prime.requires_grad_()
        x = self.target_network(s_prime)
        x = torch.max(x)
        return x

    def label(self):
        return "DQN"

# Agent following the original Double_DQN inplementation
class DDQNAgent(DQNAgent):
    def target_val(self, s_prime):
        return self.target_network(s_prime)[0,torch.argmax(self.action_network(s_prime))]

    def label(self):
        return "DDQN"

# Agent using the dueling network architecture (regular experience replay)
class DuelingAgent(DDQNAgent):
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e3):
        super(DDQNAgent, self).__init__(action_count, epsilon=epsilon, gamma=gamma, target_update_freq=target_update_freq)

        self.action_network = QDuelingNetwork(action_count).to(DEVICE)
        self.target_network = QDuelingNetwork(action_count).to(DEVICE)
        self.sync_target()
        self.init_optim(lr=0.00025)

    def label(self):
        return "Dueling DDQN"

    def maybe_clip_gradients(self):
        # As per paper, clip gradients to improve stability
        torch.nn.utils.clip_grad_norm_(self.action_network.parameters(), max_norm=10)

# Agent that uses prioritized replay with DDQN
class PriorityDDQNAgent(DDQNAgent):
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e3):
        super(DDQNAgent, self).__init__(action_count, epsilon=epsilon, gamma=gamma, target_update_freq=target_update_freq)

        def calc_td(sample):
            (s, a, r, s_prime) = sample
            return self.calc_loss(s, a, r, s_prime)

        self.replay = PrioritizedReplay(calc_td=calc_td)

    def label(self):
        return "Priority DDQN"


# Agent that uses both the Dueling Architecture and prioritized replay
class PriorityDuelingAgent(DuelingAgent):
    def __init__(self, action_count, epsilon = 0.1, gamma = 0.99, target_update_freq=1e3):
        super(PriorityDuelingAgent, self).__init__(action_count, epsilon=epsilon, gamma=gamma, target_update_freq=target_update_freq)

        def calc_td(sample):
            (s, a, r, s_prime) = sample
            return self.calc_loss(s, a, r, s_prime)

        self.replay = PrioritizedReplay(calc_td=calc_td)

    def label(self):
        return "PriorityDueling DDQN"

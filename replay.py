import torch
from collections import deque
from random import sample
import numpy as np

# Not the most optimal but it works
def hash_tensor(x):
    return hash(tuple(x.reshape(-1).tolist()))

class TensorStorage:
    def __init__(self):
        self.tensor_storage = {}

    def add_frames(self, s):
        # Takes a group of frames as a tensor where the first dimension indicates
        # distinct frames, and stores each, returning the list of hashes for retrieval
        if s is None:
            return None
        hashes = []
        for frame in s:
            hash = hash_tensor(frame)
            if hash not in self.tensor_storage:
                self.tensor_storage[hash] = frame
            hashes.append(hash)
        return hashes

    def retrieve_frames(self, hashes):
        if hashes is None:
            return None
        # Taks a list of frame hashes and returns the tensor containing those frames
        return torch.stack([self.tensor_storage[hash] for hash in hashes])

class ExperienceReplay:
    def __init__(self, maxlen=int(1e6)):
        # TODO have this passed from a config
        # TODO - verify perf
        self.experiences = deque(maxlen=int(1e6))
        self.tensor_storage = TensorStorage()

    def add_sample(self, sample):
        # Takes a sample in the shape (state, action, reward, next_state)
        # Where state/next are tensors consisting of multiple frames
        # Each individual frame only gets stored once, with it's hash stored in the
        # experiences collection
        # (s_prime may be 'None' for terminal transitions)
        (s, a, r, s_prime) = sample
        s_hash = self.tensor_storage.add_frames(s)
        s_prime_hash = self.tensor_storage.add_frames(s_prime)
        self.experiences.append((s_hash, a, r, s_prime_hash))

    def sample_replay(self, minibatch_size=32):
        # Returns a minibatch of samples from replay memory
        if minibatch_size > len(self.experiences):
            return []

        return [(self.tensor_storage.retrieve_frames(s_hash), a, r, self.tensor_storage.retrieve_frames(s_prime_hash)) 
                for (s_hash, a, r, s_prime_hash) 
                in sample(self.experiences, minibatch_size)]

# Prioritized replay from Schaul et al
# Currently just a simplified system that prioritizes high TD error magntidue, with no
# bias correction in the probabilities
class PrioritizedReplay:
    def __init__(self, calc_td, maxlen=1e6):
        self.tensor_storage = TensorStorage()
        self.experiences = []
        self.td_magnitude = []
        self.maxlen = maxlen
        self.calc_td = calc_td

    def add_sample(self, sample):
        if len(self.experiences) >= self.maxlen:
            self.experiences.pop(0)
            self.td_magnitude.pop(0)

        (s, a, r, s_prime) = sample
        s_hash = self.tensor_storage.add_frames(s)
        s_prime_hash = self.tensor_storage.add_frames(s_prime)
        self.experiences.append((s_hash, a, r, s_prime_hash))
        self.td_magnitude.append(abs(self.calc_td(sample).detach().cpu()))

    def get_sample_probabilities(self):
        # Performs softmax on td_magnitude priorities to produce probabilities
        e_x = np.exp(torch.tensor(self.td_magnitude) - np.max(self.td_magnitude))
        pr = e_x / sum(e_x)
        # I was getting 0 due to states with vastly different TD errors causing float problems,
        # so I softmax twice to ensure there are no zeros in the set of probabilities
        e_x = np.exp(pr)
        return e_x / sum(e_x)


    def sample_replay(self, minibatch_size=32):
        if len(self.experiences) < minibatch_size:
            return []

        # Select indices to sample
        sample_indices = np.random.choice(len(self.experiences), minibatch_size, replace=False, p=self.get_sample_probabilities().numpy())

        samples = []
        for idx in sample_indices:
            # Retrieve sample
            (s_hash, a, r, s_prime_hash) = self.experiences[idx]
            sample = (self.tensor_storage.retrieve_frames(s_hash), a, r, self.tensor_storage.retrieve_frames(s_prime_hash))
            # Update priority for future sampling
            self.td_magnitude[idx] = abs(self.calc_td(sample).detach().cpu())
            # Add sample to list
            samples.append(sample)
        return samples
 
            
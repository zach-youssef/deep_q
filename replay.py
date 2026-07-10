import torch
from collections import deque
from random import sample

# TODO Improve!!!
def hash_tensor(x):
    return hash(tuple(x.reshape(-1).tolist()))

class ExperienceReplay:
    def __init__(self, maxlen=int(1e6)):
        # TODO have this passed from a config
        # TODO - verify perf
        self.experiences = deque(maxlen=int(1e6))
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

    def add_sample(self, sample):
        # Takes a sample in the shape (state, action, reward, next_state)
        # Where state/next are tensors consisting of multiple frames
        # Each individual frame only gets stored once, with it's hash stored in the
        # experiences collection
        # (s_prime may be 'None' for terminal transitions)
        (s, a, r, s_prime) = sample
        s_hash = self.add_frames(s)
        s_prime_hash = self.add_frames(s_prime)
        self.experiences.append((s_hash, a, r, s_prime_hash))

    def sample_replay(self, minibatch_size=32):
        # Returns a minibatch of samples from replay memory
        if minibatch_size > len(self.experiences):
            return []

        return [(self.retrieve_frames(s_hash), a, r, self.retrieve_frames(s_prime_hash)) 
                for (s_hash, a, r, s_prime_hash) 
                in sample(self.experiences, minibatch_size)]

# Prioritized replay from Schaul et al
# TODO: Implement
class PrioritizedReplay:
    def __init__(self):
        # TODO
        pass

    def add_sample(self, sample):
        # TODO
        pass

    def sample_replay(self, minibatch_size=32):
        # TODO
        return []
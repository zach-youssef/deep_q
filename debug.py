from ale import *
from networks import *
from copy import deepcopy
from replay import *
import numpy as np
from agent import DEVICE

env = load_envs('breakout', 1)
action_count = env.action_space[0].n

obs, _ = env.reset();

net = QNetwork(action_count).to(DEVICE)

s = torch.tensor(obs[0], dtype=torch.float, device=DEVICE)

q_vals = net(s)

print(f"Q values: {q_vals}")

action = torch.argmax(q_vals)

print(f"Selected action: {action}")

obs, rewards, terminations, truncations, info = env.step(np.array([action]))

s_prime = torch.tensor(obs[0], dtype=torch.float, device=DEVICE)

replay = ExperienceReplay()

replay.add_sample((s, action, rewards[0], s_prime))
sample = replay.sample_replay(1)
(s, action, r, s_prime) = sample[0]

q_next = net(s_prime)
print(f"Q(sprime): {q_next}")

current = net(s)
target = r + 0.9 * torch.max(q_next)
print(f"Current: {current[0, action]}, Target: {target}")
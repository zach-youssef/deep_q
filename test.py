# TODO move shared functionality with train.py

from ale import load_envs
from agent import *
import torch
import numpy as np

SIMULTANEOUS_GAMES = 2 #4
SIMULTANEOUS_AGENTS = 5

# Kills each game after this many frames
# (effetively 30 minutes of play)
MAX_FRAMES = 108000

if __name__ == "__main__":
    # TODO: read models available instead of this hardcoded test
    # Here i'm just running them all 5 times and taking the average score
    rom_name = 'breakout'#"alien"
    envs = load_envs(rom_name, count=1)
    action_count = envs.action_space[0].n

    for agent in [DQNAgent(action_count, epsilon=0), 
                  DDQNAgent(action_count, epsilon=0), 
                  DuelingAgent(action_count, epsilon=0)]:#, 
                  #PriorityDDQNAgent(action_count, epsilon=0),
                  #PriorityDuelingAgent(action_count, epsilon=0)]:
        agent.q_network().load_state_dict(torch.load(f'models/{agent.label()}_{rom_name}.pth'))
        print(f"Testing {agent.label()}...")
        with torch.no_grad():
            avg_score = 0
            for i in range(5):
                print(f"Game {i}...")
                score = 0.0
                obs, _ = envs.reset()
                s = torch.tensor(obs, dtype=torch.float32)
                terminated = False
                frame = 0
                while not (terminated or frame > MAX_FRAMES):
                    #actions = agent.get_action(s)
                    actions = np.array([np.random.randint(0, action_count)])
                    next_obs, r, term, _, _ = envs.step(actions)
                    score += r[0]
                    terminated = term[0]
                    s = torch.tensor(next_obs, dtype=torch.float32)
                    frame += 1
                avg_score += score / 5.0
        print(f"Average score: {avg_score}")
                    


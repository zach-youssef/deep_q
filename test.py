# TODO move shared functionality with train.py

from ale import load_envs
from agent import *
import torch
import numpy as np
from matplotlib import pyplot as plt
import sys
import json

# Kills each game after this many frames
# (effetively 30 minutes of play)
MAX_FRAMES = 108000

SAVE_FREQ = int(1e3) # Number of training frames between model caches
TRAINING_FRAMES = int(2e5) # Max total number of training frames

TEST_GAMES = 5 # How many games should be played to compute average score

def find_avg_score(agent, rom_name, iteration):
    agent.q_network().load_state_dict(torch.load(f'models/{agent.label()}_{rom_name}_{iteration}.pth', map_location=DEVICE))
    print(f"Testing {agent.label()} ({iteration} training frames)")
    with torch.no_grad():
        avg_score = 0
        for i in range(TEST_GAMES):
            print(f"Game {i}...")
            score = 0.0
            obs, _ = envs.reset()
            s = torch.tensor(obs, dtype=torch.float32, device=DEVICE)
            terminated = False
            frame = 0
            while not (terminated or frame > MAX_FRAMES):
                actions = agent.get_action(s)
                next_obs, r, term, _, _ = envs.step(actions)
                score += r[0]
                terminated = term[0]
                s = torch.tensor(next_obs, dtype=torch.float32, device=DEVICE)
                frame += 1
            avg_score += score / TEST_GAMES
    return avg_score


if __name__ == "__main__":
    # Read in rom name
    for rom_name in sys.argv[1:]:
        # Load the corresponding game environment
        envs = load_envs(rom_name, count=1)
        action_count = envs.action_space[0].n

        episodes = range(SAVE_FREQ, TRAINING_FRAMES + SAVE_FREQ, SAVE_FREQ);

        scores = {}

        # Generate test results
        for agent in [DQNAgent(action_count, epsilon=0), 
                    DDQNAgent(action_count, epsilon=0), 
                    DuelingAgent(action_count, epsilon=0), 
                    PriorityDDQNAgent(action_count, epsilon=0),
                    PriorityDuelingAgent(action_count, epsilon=0)]:
            scores[agent.label()] = []
            for episode in episodes:
                try:
                    scores[agent.label()].append(find_avg_score(agent, rom_name, episode))
                except:
                    continue

        # Save results as JSON
        with open(f"results/{rom_name}.json", 'w') as f:
            json.dump(scores, f)
            f.close()

        # Create training plot
        for agent in scores:
            if len(scores[agent]) > 0:
                plt.plot(episodes[0:len(scores[agent])], scores[agent], label=agent)
        plt.title(f"{rom_name} Training Performance")
        plt.ylabel("Average score")
        plt.xlabel("Frames Played")
        plt.legend()
        plt.savefig(f"results/{rom_name}_plot.png")

        envs.close()
                    


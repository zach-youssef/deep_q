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
TRAINING_FRAMES = int(120000) # Max total number of training frames

TEST_GAMES = 5 # How many games should be played to compute average score

def find_avg_score(agent, rom_name, iteration, seeds=[]):
    model = f'seeded/{agent.label()}_{rom_name}_{iteration}'
    models = [model]
    for seed in seeds:
        models.append(model + f'_seed{seed}')
    total_avg = 0
    models_ran = 0
    for model in models:
        try:
            agent.q_network().load_state_dict(torch.load(f'{model}.pth', map_location=DEVICE))
        except:
            continue
        print(f"Testing {model}")
        avg_score = 0
        with torch.no_grad():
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
                models_ran +=1
        total_avg += avg_score
    if models_ran == 0:
        print(f"No models for {agent.label()} iteration {iteration}")
        assert(False) # this is bad but it's late
    return total_avg / models_ran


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
                    scores[agent.label()].append(find_avg_score(agent, rom_name, episode, [1, 2, 36, 42]))
                except:
                    continue

        # Save results as JSON
        with open(f"results/{rom_name}_seeded.json", 'w') as f:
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
        plt.savefig(f"results/{rom_name}_seeded_plot.png")

        envs.close()
                    


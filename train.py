from ale import load_env_names, load_envs
from agent import *
from math import ceil

# TODO double check papers
# 18 Million frames
TRAINING_FRAMES = 18e6
SIMULTANEOUS_GAMES = 4

if __name__ == "__main__":
    game_list = load_env_names()
    assert(len(game_list) == 57)

    for rom_name in game_list:
        # Load game into emulator
        # TODO: make this so I can train multiple agents on a game at once?
        envs = load_envs(rom_name, count=SIMULTANEOUS_GAMES)

        # TODO Paraterize agent type
        action_count = envs.action_space[0].n
        agent = DQNAgent(action_count)

        # Reset envs
        obs, info = envs.reset()

        # Each step processes a frame from multiple games
        max_steps = ceil(TRAINING_FRAMES / SIMULTANEOUS_GAMES)
        for step in range(max_steps):
            print(f"Running step {step}/{max_steps} for {rom_name}")
            # Convert observation to tensor
            s = torch.tensor(obs, dtype=torch.float32)

            # Get next action for each active simulation
            actions = agent.get_action(s)

            # Update the environments
            next_obs, rewards, terminations, truncations, info = envs.step(actions)

            # Convert obsrvation to tensor
            s_prime = torch.tensor(next_obs, dtype=torch.float32)

            # Update the agent
            agent.update(s, actions, rewards, terminations, s_prime)

            # Repeat
            obs = next_obs

        # Save the training result
        torch.save(agent.q_network().state_dict(), f"dqn_{rom_name}.pth")

        # Close the game
        envs.close()
        break # TODO Only run 1 game for now

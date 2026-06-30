from ale import load_env_names, load_envs
from agent import *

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

        # TODO Create agent for the game's action set
        # (should be parametrized real agent type not base class)
        action_count = len(envs.action_space)
        agent = AtariAgent(action_count)

        # Reset envs
        obs, info = envs.reset()

        # Each step processes a frame from multiple games
        for _step in range(TRAINING_FRAMES / SIMULTANEOUS_GAMES):
            # Get next action for each active simulation
            actions = agent.get_action(obs)

            # Update the environments
            next_obs, rewards, terminations, truncations, info = envs.step(actions)

            # Update the agent
            agent.update(obs, actions, rewards, terminations, next_obs)

            # Repeat
            obs = next_obs

        # Close the game
        envs.close()
        break # TODO Only run 1 for now

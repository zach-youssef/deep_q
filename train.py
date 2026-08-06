from ale import load_env_names, load_envs
from agent import *
from math import ceil

# TODO double check papers
# 18 Million frames
TRAINING_FRAMES = 1e5#2e6 #18e6
SIMULTANEOUS_GAMES = 1
SIMULTANEOUS_AGENTS = 5

EPSILON = 0.1 # epsilon-greedy exploration constant
GAMMA = 0.9 # discount factor
C = 1e3 # Frequency of updating target network

def create_agents(action_count):
    return [
        DQNAgent(action_count, epsilon=EPSILON, gamma=GAMMA, target_update_freq=C),
        DDQNAgent(action_count, epsilon=EPSILON, gamma=GAMMA, target_update_freq=C),
        DuelingAgent(action_count, epsilon=EPSILON, gamma=GAMMA, target_update_freq=C),
        PriorityDDQNAgent(action_count, epsilon=EPSILON, gamma=GAMMA, target_update_freq=C),
        PriorityDuelingAgent(action_count, epsilon=EPSILON, gamma=GAMMA, target_update_freq=C),
    ]

# TODO Track scores & error over time (probably best to write out to file directly?)
if __name__ == "__main__":
    game_list = load_env_names()
    assert(len(game_list) == 57)

    for rom_name in ["zaxxon"]:#game_list:
        # Load game into emulator, creating parallel environments for each agent
        envs = load_envs(rom_name, count=(SIMULTANEOUS_GAMES * SIMULTANEOUS_AGENTS))

        # Create agents for each technique being trained
        action_count = envs.action_space[0].n
        agents = create_agents(action_count)[0:SIMULTANEOUS_AGENTS]

        # Reset envs
        obs, info = envs.reset()

        # Each step processes a frame from multiple games
        max_steps = ceil(TRAINING_FRAMES / SIMULTANEOUS_GAMES)
        for step in range(max_steps):
            if step % 10 == 0:
                print(f"Running step {step}/{max_steps} for {rom_name}")
            # Convert observations to tensor
            s = torch.tensor(obs, dtype=torch.float32)

            # Get each agent's next action for each active simulation
            actions = np.array([], dtype=np.int32)
            for i, agent in enumerate(agents):
                env_idx = i * SIMULTANEOUS_GAMES
                actions = np.concat((actions, agent.get_action(s[env_idx:env_idx + SIMULTANEOUS_GAMES])))
                #print(f"Actions: {actions}")

            # Update the environments
            next_obs, rewards, terminations, truncations, info = envs.step(actions)

            # Convert obsrvation to tensor
            s_prime = torch.tensor(next_obs, dtype=torch.float32)

            # Update the agents
            for i, agent in enumerate(agents):
                env_idx = i * SIMULTANEOUS_GAMES
                agent.update(s[env_idx:env_idx + SIMULTANEOUS_GAMES], 
                             actions[env_idx:env_idx + SIMULTANEOUS_GAMES], 
                             rewards[env_idx:env_idx + SIMULTANEOUS_GAMES], 
                             terminations[env_idx:env_idx + SIMULTANEOUS_GAMES], 
                             s_prime[env_idx:env_idx + SIMULTANEOUS_GAMES])
                # maybe save intermediate weights
                if step and step % 1000 == 0:
                    torch.save(agent.q_network().state_dict(), f"models/{agent.label()}_{rom_name}_{step}.pth")


            # Repeat
            obs = next_obs

        # Save the training results
        for agent in agents:
            torch.save(agent.q_network().state_dict(), f"models/{agent.label()}_{rom_name}_final.pth")

        # Close the game
        envs.close()

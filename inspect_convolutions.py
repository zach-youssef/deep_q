import torch
import sys
from ale import load_envs
from matplotlib import pyplot as plt
from agent import *
import torchvision.transforms as T

def agent_filters(agent):
    first_conv_layer = agent.q_network().conv.conv1
    return first_conv_layer.weight

def plot_filters(agent):
    filters = agent_filters(agent)
    _, axs = plt.subplots(4, 8)
    for i in range(32):
        filter = T.ToPILImage()(filters[i])
        axs[i % 4, i // 4].imshow(filter)
        axs[i % 4, i // 4].axis('off')
    plt.show()

def plot_convolutions(agent, frame):
    _, axs = plt.subplots(5, 8)
    filtered = agent.q_network().conv.conv1(frame)
    for i in range(32):
        axs[i % 4, i // 4].imshow(T.ToPILImage()(filtered[i]), cmap='seismic')
        axs[i % 4, i // 4].axis('off')
    for i in range(8):
        axs[4, i].axis('off')
        if i < 4:
            axs[4, i].imshow(T.ToPILImage()(frame[i]), cmap='gray')
    axs[0,0].set_title(agent.label())
    axs[4,0].set_title('Input frames')
    plt.show()

if __name__ == '__main__':
    rom_name = sys.argv[1]
    env = load_envs(rom_name)
    action_count = env.action_space[0].n
    agent = [DQNAgent(action_count, epsilon=0), 
             DDQNAgent(action_count, epsilon=0), 
             DuelingAgent(action_count, epsilon=0), 
             PriorityDDQNAgent(action_count, epsilon=0),
               PriorityDuelingAgent(action_count, epsilon=0)][int(sys.argv[2])]
    weight_path = f'models/{agent.label()}_{rom_name}_{sys.argv[3]}.pth'
    agent.q_network().load_state_dict(torch.load(weight_path))
    obs, _ = env.reset()
    for _ in range(4):
        obs, _, _, _, _ = env.step(np.zeros(1, dtype=np.int32))

    #plot_filters(agent)
    s = torch.tensor(obs[0], dtype=torch.float32)
    plot_convolutions(agent, s)
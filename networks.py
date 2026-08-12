import torch
import torch.nn as nn
from math import sqrt
from GaborNet import GaborConv2d

FORCE_GABOR=False

def rectify(x):
    x = torch.clamp(x, min=0, max=None)
    return x

# Represents the shared CNN architecture used by both structures
class QConvolutionStack(nn.Module):
    def __init__(self):
        super(QConvolutionStack, self).__init__()
        # 4 Input channels (4 greyscale images of last 4 frames)
        # 32 8x8 filters, stride 4
        self.conv1 = nn.Conv2d(4, 32, 8, 4)

        # 32 input channels from previous layer,
        # 64 4x4 filters, stride 2
        self.conv2 = nn.Conv2d(32, 64, 4, 2)

        # 64 input channels from previous layer,
        # 64 3x3 filters, stride 1
        self.conv3 = nn.Conv2d(64, 64, 3, 1)

    # Returns the number of values in the network output
    def output_size(self):
        return 64 * 7 * 7

    def forward(self, x):
        x = rectify(self.conv1(x))
        x = rectify(self.conv2(x))
        x = rectify(self.conv3(x))
        return x

# Replace the first convolution layer with a gabor filter layer
# that learns gabor function parameters instead of the convolution
# weights themselves
# https://arxiv.org/pdf/1904.13204
class GaborConvolutionStack(QConvolutionStack):
    def __init__(self):
        super(GaborConvolutionStack, self).__init__()
        self.gabor = GaborConv2d(4, 32, 8, stride=4)

# Represents the baseline / single stream Q function neural network
class QNetwork(nn.Module):
    def __init__(self, action_count):
        super(QNetwork, self).__init__()
        self.conv = GaborConvolutionStack() if FORCE_GABOR else QConvolutionStack()
        self.fc1 = nn.Linear(self.conv.output_size() ,512)
        self.fc2 = nn.Linear(512, action_count)

    def forward(self, x):
        # Apply convolution stack
        x = self.conv(x)

        # Flatten data
        x = x.view(-1, self.conv.output_size())

        # Apply fully connected layers
        x = rectify(self.fc1(x))
        x = rectify(self.fc2(x))

        return x

# Represents the dueling architecture Q network
class QDuelingNetwork(nn.Module):
    def __init__(self, action_count):
        super(QDuelingNetwork, self).__init__()
        self.a_recip = 1.0 / action_count
        
        self.conv = GaborConvolutionStack() if FORCE_GABOR else QConvolutionStack()

        # Advantage path of network
        self.fc1_a = nn.Linear(self.conv.output_size() ,512)
        self.fc2_a = nn.Linear(512, action_count)

        # Value path of network
        self.fc1_v = nn.Linear(self.conv.output_size() ,512)
        self.fc2_v = nn.Linear(512, 1)

        # Since the convolution stack receives gradients from both MLP branches,
        # scale those gradients to improve stability
        scale_grad = lambda grad: grad * (1.0 / sqrt(2))
        for p in self.fc1_a.parameters():
            p.register_hook(scale_grad)
        for p in self.fc1_v.parameters():
            p.register_hook(scale_grad)

    def forward(self, x):
        # Apply convolution stack
        x = self.conv(x)

        # Flatten data
        x = x.view(-1, self.conv.output_size())

        # Apply advantage branch of network
        a = rectify(self.fc1_a(x))
        a = rectify(self.fc2_a(a))

        # Apply value branch of network
        v = rectify(self.fc1_v(x))
        v = rectify(self.fc2_v(v))

        # Combine dueling branch results
        q = v + (a - (self.a_recip * torch.sum(a)))
        q = rectify(q)

        return q

import torch
import torch.nn as nn
import torch.nn.functional as F

class ShotCNN(nn.Module):
    def __init__(self):
        super(ShotCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32*10*10, 128)  # assuming 10x10 court grid
        self.fc2 = nn.Linear(128, 2)         # output: made or missed

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Example usage
if __name__ == "__main__":
    model = ShotCNN()
    sample_input = torch.randn(1, 1, 10, 10)  # batch_size=1, 1 channel, 10x10
    output = model(sample_input)
    print(output)

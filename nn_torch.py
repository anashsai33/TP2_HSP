
import torch
import torch.nn as nn

class SimpleNN(nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.fc = nn.Linear(d, c)

    def forward(self, x):
        return torch.softmax(self.fc(x), dim=1)

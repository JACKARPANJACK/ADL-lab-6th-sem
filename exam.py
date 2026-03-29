import torch
import torch.nn as nn

class CustomNetwork(nn.Module):
    def __init__(self):
        super(CustomNetwork, self).__init__()
        self.layer1 = nn.Linear(400, 200)
        self.layer2 = nn.Linear(200, 100)
        self.layer3 = nn.Linear(100, 30)
        self.layer4 = nn.Linear(30, 100)
        self.layer5 = nn.Linear(100, 200)
        self.layer6 = nn.Linear(200, 400)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        x = self.relu(self.layer4(x))
        x = self.relu(self.layer5(x))
        x = self.layer6(x)

import torch
from torch import nn


class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.path = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels, growth*4, 1, bias=False),
                                  nn.BatchNorm2d(growth*4), nn.ReLU(),
                                  nn.Conv2d(growth*4, growth, 3, padding=1, bias=False))

    def forward(self, x):
        return torch.cat((x, self.path(x)), 1)


def densenet(growth=24, depth=7):
    channels = 2*growth
    layers = [nn.Conv2d(3, channels, 3, padding=1, bias=False)]
    for stage in range(3):
        for _ in range(depth):
            layers.append(DenseLayer(channels, growth))
            channels += growth
        if stage < 2:
            layers.extend((nn.BatchNorm2d(channels), nn.ReLU(),
                           nn.Conv2d(channels, channels//2, 1, bias=False), nn.AvgPool2d(2)))
            channels //= 2
    layers.extend((nn.BatchNorm2d(channels), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                   nn.Flatten(), nn.Linear(channels, 100)))
    return nn.Sequential(*layers)

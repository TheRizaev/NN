import torch
from torch import nn
from dense import densenet
import models


def conv(ci, co, kernel, stride=1, groups=1, activate=True):
    seq = [nn.Conv2d(ci, co, kernel, stride, kernel//2, groups=groups, bias=False), nn.BatchNorm2d(co)]
    if activate:
        seq.append(nn.ReLU(inplace=True))
    return nn.Sequential(*seq)


class InvertedBlock(nn.Module):
    def __init__(self, ci, co, stride, expand):
        super().__init__()
        mid = ci * expand
        self.path = nn.Sequential(conv(ci, mid, 1), conv(mid, mid, 3, stride, mid),
                                  conv(mid, co, 1, activate=False))
        self.skip = stride == 1 and ci == co

    def forward(self, x):
        y = self.path(x)
        return x + y if self.skip else y


class GroupBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        mid = co // 2
        self.path = nn.Sequential(conv(ci, mid, 1), conv(mid, mid, 3, stride, groups=8),
                                  conv(mid, co, 1, activate=False))
        self.shortcut = nn.Identity() if stride == 1 and ci == co else conv(ci, co, 1, stride, activate=False)

    def forward(self, x):
        return torch.relu(self.path(x) + self.shortcut(x))


def stages(width, inverted):
    layers = [conv(3, width, 3)]
    ci = width
    for stage, blocks in enumerate((2, 3, 4) if inverted else (3, 3, 3)):
        co = width * 2**stage
        for i in range(blocks):
            stride = 2 if stage and i == 0 else 1
            layers.append(InvertedBlock(ci, co, stride, expand=3) if inverted else GroupBlock(ci, co, stride))
            ci = co
    layers.extend((nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ci, 100)))
    return nn.Sequential(*layers)


def make(arch, spec):
    if arch in ("sep131", "sep_deep"):
        return models.SepNet(spec["width"], spec["depth"])
    if arch == "wrn38":
        return models.WRN(38, 2)
    if arch == "dense24":
        return densenet(spec["growth"], spec["depth"])
    if arch in ("inverted", "resnext"):
        return stages(spec["width"], inverted=arch == "inverted")
    raise KeyError(arch)

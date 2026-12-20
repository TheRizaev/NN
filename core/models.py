import torch
import torch.nn.functional as F
from torch import nn


class TinyNet(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.stem_norm = nn.BatchNorm2d(8, affine=False)
        self.spatial = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.mix = nn.Conv2d(8, 8, 1, bias=False)
        self.norms = nn.ModuleList(nn.BatchNorm2d(8, affine=False) for _ in range(3))
        self.output_norm = nn.BatchNorm1d(12, affine=False)
        self.group_weights = nn.Parameter(torch.randn(20, 12) * 0.25)
        self.class_weights = nn.Parameter(torch.randn(100, 4) * 0.4)
        self.gates = nn.Parameter(torch.zeros(4, 2))
        self.stats = nn.ModuleList(nn.BatchNorm1d(24, affine=False) for _ in range(4))
        self.register_buffer("groups", groups.clone())

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.stem_norm(self.stem(x))), 2)
        maps = [x]
        for norm in self.norms:
            x = F.avg_pool2d(F.relu(x + norm(self.mix(F.relu(self.spatial(x))))), 2)
            maps.append(x)
        return self.head(x, maps)

    def head(self, x, maps):
        group = self.group_weights[self.groups]
        w = self.class_weights
        fine = torch.cat((w, w.square(), w * w.roll(1, dims=1)), dim=1)
        top_bottom = (x[:, :4, 0] - x[:, :4, 1]).mean(dim=2)
        features = self.output_norm(torch.cat((x.mean(dim=(2, 3)), top_bottom), dim=1))
        logits = F.linear(features, group + fine)
        for i, (layer, norm) in enumerate(zip(maps, self.stats)):
            top, bottom = layer.chunk(2, dim=2)
            std, mean = torch.std_mean(layer, dim=(2, 3), unbiased=False)
            a, b = norm(torch.cat((mean, std, (top - bottom).mean(dim=(2, 3))), dim=1)).chunk(2, dim=1)
            logits = logits + self.gates[i, 0] * F.linear(a, (group + fine).roll(i + 1, dims=1))
            logits = logits + self.gates[i, 1] * F.linear(b, group.roll(2 * i, dims=1) * fine)
        return logits


class MirrorConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(torch.empty(channels, 1, 3, 2).uniform_(-1 / 3, 1 / 3))

    def forward(self, x):
        side, middle = self.weight.unbind(3)
        return F.conv2d(x, torch.stack((side, middle, side), dim=3), padding=1, groups=self.channels)


class MirrorNet(TinyNet):
    def __init__(self, groups, inner="relu", alive=False):
        super().__init__(groups)
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 1, bias=False), MirrorConv(8))
        self.spatial = MirrorConv(8)
        del self.mix
        self.mixes = nn.ModuleList(nn.Conv2d(8, 8, 1, bias=False) for _ in range(3))
        self.inner = inner
        if inner == "norm":
            self.inner_norms = nn.ModuleList(nn.BatchNorm2d(8, affine=False) for _ in range(3))
        if alive:
            revive(self.spatial.weight)

    def activate(self, x, i):
        if self.inner == "norm":
            return F.relu(self.inner_norms[i](x))
        if self.inner == "none":
            return x
        return F.leaky_relu(x, 0.1) if self.inner == "leaky" else F.relu(x)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.stem_norm(self.stem(x))), 2)
        maps = [x]
        for i, (norm, mix) in enumerate(zip(self.norms, self.mixes)):
            x = F.avg_pool2d(F.relu(x + norm(mix(self.activate(self.spatial(x), i)))), 2)
            maps.append(x)
        return self.head(x, maps)


@torch.no_grad()
def revive(weight):
    side, middle = weight.unbind(3)
    total = (2 * side + middle).sum(dim=(1, 2))
    weight.mul_(torch.where(total < 0, -1.0, 1.0).view(-1, 1, 1, 1))


class AxialFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.vertical = nn.Parameter(torch.randn(8,1,5,1) * .15)
        self.horizontal = nn.Parameter(torch.randn(8,1,1,3) * .15)
        with torch.no_grad():
            self.vertical[:,:,2,0] += .6
            self.horizontal[:,:,0,2] += .6

    def forward(self,x):
        h = self.horizontal
        kernel = self.vertical * torch.cat((h,h[...,:2].flip(-1)),dim=-1)
        return F.conv2d(x,kernel,padding=2,groups=8)


class AxialMirror(MirrorNet):
    def __init__(self, groups):
        super().__init__(groups, alive=True)
        self.stem[1] = AxialFilter()
        self.spatial = AxialFilter()


class SepBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.stride, self.extra = stride, outputs - inputs
        self.dw = nn.Conv2d(inputs, inputs, 3, stride, 1, groups=inputs, bias=False)
        self.bn1 = nn.BatchNorm2d(inputs)
        self.pw = nn.Conv2d(inputs, outputs, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)

    def forward(self, x):
        y = self.bn2(self.pw(F.relu(self.bn1(self.dw(x)))))
        if self.stride > 1:
            x = F.avg_pool2d(x, self.stride)
        if self.extra:
            x = F.pad(x, (0, 0, 0, 0, 0, self.extra))
        return F.relu(x + y)


class SepNet(nn.Module):
    def __init__(self, width, blocks, classes=100):
        super().__init__()
        widths = (width, 2 * width, 4 * width)
        layers = [nn.Conv2d(3, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        inputs = width
        for stage, outputs in enumerate(widths):
            for b in range(blocks):
                layers.append(SepBlock(inputs, outputs, 2 if stage and not b else 1))
                inputs = outputs
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(inputs, classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FactorHead(nn.Module):
    def __init__(self, features, groups):
        super().__init__()
        assert features % 3 == 0
        self.norm = nn.BatchNorm1d(features, affine=False)
        self.group_weights = nn.Parameter(torch.randn(20, features) * 0.25)
        self.class_weights = nn.Parameter(torch.randn(100, features // 3) * 0.4)
        self.bias = nn.Parameter(torch.zeros(100))
        self.register_buffer("groups", groups.clone())

    def forward(self, x):
        w = self.class_weights
        fine = torch.cat((w, w.square(), w * w.roll(1, dims=1)), dim=1)
        return F.linear(self.norm(x), self.group_weights[self.groups] + fine, self.bias)


class FactorNet(nn.Module):
    def __init__(self, widths, groups, blocks=2):
        super().__init__()
        layers = [nn.Conv2d(3, widths[0], 3, padding=1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
        inputs = widths[0]
        for stage, outputs in enumerate(widths):
            for b in range(blocks):
                layers.append(SepBlock(inputs, outputs, 2 if stage and not b else 1))
                inputs = outputs
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), FactorHead(inputs, groups)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class WideBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or inputs != outputs:
            self.shortcut = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        y = self.conv2(F.relu(self.bn2(self.conv1(o))))
        return y + (x if self.shortcut is None else self.shortcut(o))


class WRN(nn.Module):
    def __init__(self, width, blocks, classes=100):
        super().__init__()
        widths = (width, 2 * width, 4 * width)
        layers = [nn.Conv2d(3, 16, 3, padding=1, bias=False)]
        inputs = 16
        for stage, outputs in enumerate(widths):
            for b in range(blocks):
                layers.append(WideBlock(inputs, outputs, 2 if stage and not b else 1))
                inputs = outputs
        layers += [nn.BatchNorm2d(inputs), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                   nn.Linear(inputs, classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def widest(build, budget, start=1, stop=512):
    best = None
    for width in range(start, stop):
        if sum(p.numel() for p in build(width).parameters()) > budget:
            break
        best = width
    return best

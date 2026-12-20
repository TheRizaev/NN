import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import pickle
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / 'cifar-100-python'
OUT = ROOT / 'results'
PAUSE = PROJECT / 'queue_logs' / 'axial_only.pause'
TZ = timezone(timedelta(hours=5))
CUTOFF = datetime(2100, 1, 1, tzinfo=TZ)
TRAIN_STOP = CUTOFF - timedelta(seconds=75)
TEACHERS = {
    10000: ('experiments/p10k/results/f3_48_e900/seed42/best.pt',9988,863,51.88,
            'e73face69d688864fd4805ea74187d2922bb871192bf18268ceff0217c0691b1'),
    50000: ('param_study/p50k/seed42/best.pt',49950,370,68.68,
            '19cb26fe2e6e5b60a2a9ad88625c9eaac7230e4dd8d958687f9b0d24794dbb9c'),
    500000: ('experiments/big/protected/p500k_sep_7868_s42_e190/best.pt',499872,190,78.68,
             '1a434a01d9c0c6534ef2a03037fe7d71ec9ffb7cc610d84dd1f016261271c0b7'),
}
TEACHER_FOR = {1000:10000,5000:10000,10000:50000,50000:500000,100000:500000}
GCE_SOURCE = PROJECT / 'experiments/p5k/results/factor30_e900/seed42/best.pt'
GCE_SHA256 = 'ccbd825951e6fe82b9ecd48098c480bc3888ceb67fbcec381abaf8968697cc2d'
WIDTHS = {
    10000: {'222': (16,24,48), '441': (17,23,51), '341': (18,25,48),
            '251': (16,24,51), '331': (17,28,54)},
    5000: {'222': (10,13,30), '441': (10,13,33), '341': (10,14,33),
           '251': (11,13,33), '331': (11,14,36)},
}
GROUP_WIDTHS = {10000: (16,26,54), 5000: (11,17,30)}


def dataset():
    with (DATA / 'train').open('rb') as handle:
        raw = pickle.load(handle, encoding='bytes')
    pixels = raw[b'data'].reshape(-1, 3, 32, 32)
    labels = np.asarray(raw[b'fine_labels'], dtype=np.int64)
    coarse = np.asarray(raw[b'coarse_labels'])
    groups = np.empty(100, dtype=np.int64)
    groups[labels] = coarse
    if pixels.shape != (50000, 3, 32, 32) or not np.array_equal(groups[labels], coarse):
        raise ValueError('invalid CIFAR-100 train file')
    rng = np.random.default_rng(42)
    by_class = np.stack([rng.permutation(np.flatnonzero(labels == c)) for c in range(100)])
    return pixels, labels, by_class[:, 50:].flatten(), by_class[:, :50].flatten(), torch.from_numpy(groups)


def load_data(raw):
    pixels, labels, train, val, groups = raw
    images = torch.from_numpy(pixels).to('cuda', memory_format=torch.channels_last)
    train_ids = torch.as_tensor(train, device='cuda')
    std, mean = torch.std_mean(images[train_ids].float().div_(255), dim=(0, 2, 3), unbiased=False)
    torch.cuda.empty_cache()
    return dict(images=images, labels=torch.as_tensor(labels, device='cuda'), train=train_ids,
                val=torch.as_tensor(val, device='cuda'), mean=mean[None,:,None,None], std=std[None,:,None,None])


def normalize(x, data):
    return x.float().div_(255).sub_(data['mean']).div_(data['std'])


def shift(x):
    x = F.pad(x, (2, 2, 2, 2), mode="reflect")
    top, left = torch.randint(5, (2,)).tolist()
    x = x[:, :, top:top + 32, left:left + 32]
    return x.flip(3) if torch.rand(()).item() < 0.5 else x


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
        if hasattr(self,'code_scale'):
            z = torch.tanh(w*self.code_scale)
            fine = torch.cat((w,z*z.roll(1,1),z*z.roll(2,1)-z.square()),1)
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


class SepBlock(nn.Module):
    def __init__(self, inputs, outputs, stride, groups=1):
        super().__init__()
        self.stride, self.extra = stride, outputs - inputs
        self.dw = nn.Conv2d(inputs, inputs, 3, stride, 1, groups=inputs, bias=False)
        self.bn1 = nn.BatchNorm2d(inputs)
        self.pw = nn.Conv2d(inputs, outputs, 1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)

    def forward(self, x):
        y = F.relu(self.bn1(self.dw(x)))
        if self.pw.groups > 1:
            y = F.channel_shuffle(y, self.pw.groups)
        y = self.bn2(self.pw(y))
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


class ContrastMirror(MirrorNet):
    def __init__(self, groups):
        super().__init__(groups, alive=True)
        self.contrast = nn.Parameter(torch.zeros(4, 8))

    def head(self, x, maps):
        enriched = []
        for i, layer in enumerate(maps):
            features = layer.float()
            mean = F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
            second = F.avg_pool2d(features.square(), 3, 1, 1, count_include_pad=False)
            deviation = (second - mean.square()).clamp_min(0).add(1e-5).sqrt()
            enriched.append(features + self.contrast[i, :, None, None] * deviation)
        return super().head(x, enriched)


class MultiScaleFactor(nn.Module):
    def __init__(self, widths, blocks, groups, multiscale, grouped=False):
        super().__init__()
        inputs = widths[0]
        self.stem = nn.Sequential(nn.Conv2d(3, inputs, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(inputs), nn.ReLU())
        self.stages = nn.ModuleList()
        for stage, (width, count) in enumerate(zip(widths, blocks)):
            layers = []
            for block in range(count):
                pointwise_groups = 2 if grouped and stage == 2 and block == count-1 else 1
                layers.append(SepBlock(inputs, width, 2 if stage and block == 0 else 1, pointwise_groups))
                inputs = width
            self.stages.append(nn.Sequential(*layers))
        self.head = FactorHead(inputs, groups)
        self.width = inputs
        self.mix = nn.Parameter(torch.tensor([0.1, 0.1, 0.1, 0.1, 1., 0.1])) if multiscale else None

    def forward(self, x):
        x = self.stem(x)
        stats = []
        for stage in self.stages:
            x = stage(x)
            if self.mix is not None:
                std, mean = torch.std_mean(x.float(), dim=(2,3), unbiased=False)
                stats.extend([mean, std])
        if self.mix is None:
            return self.head(x.mean((2,3)))
        fused = torch.zeros_like(stats[-2])
        for i, value in enumerate(stats):
            tiled = value.repeat(1, math.ceil(self.width / value.shape[1]))[:, :self.width]
            fused = fused + self.mix[i] * tiled.roll((i - 4) * 7, dims=1)
        return self.head(fused)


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


class MomentMirror(MirrorNet):
    def __init__(self, groups):
        super().__init__(groups,alive=True)
        self.moment_gates = nn.Parameter(torch.zeros(4,2))
        self.moment_norm = nn.ModuleList(nn.BatchNorm1d(12,affine=False) for _ in range(4))

    def head(self,x,maps):
        logits = super().head(x,maps)
        w = self.class_weights
        weight = self.group_weights[self.groups] + torch.cat((w,w.square(),w*w.roll(1,1)),1)
        for i, layer in enumerate(maps):
            cols = layer.mean(2)
            pos = torch.linspace(-1,1,cols.size(2),device=x.device)
            mass = cols / cols.sum(2,keepdim=True).clamp_min(1e-4)
            center = (mass*pos).sum(2)
            spread = (mass*pos.square()).sum(2) - center.square()
            features = torch.cat((center.abs(),spread.reshape(len(x),4,2).mean(2)),1)
            scaled = self.moment_norm[i](features)
            logits = logits + F.linear(torch.cat((scaled[:,:8]*self.moment_gates[i,0],
                                                   scaled[:,8:]*self.moment_gates[i,1]),1),weight.roll(i,1))
        return logits


NEW_WIDTHS = {
    10000: dict(dense=(12,18,35), inverted=(8,14,21), butterfly=(16,32,60), tied=(16,24,42),
                ghost=(18,30,54), partial=(14,22,48)),
    5000: dict(dense=(8,14,18), inverted=(6,9,12), butterfly=(8,16,36), tied=(10,15,24),
               ghost=(12,16,30), partial=(8,16,30)),
}


def project(cin,cout,groups=1):
    return nn.Sequential(nn.Conv2d(cin,cout,1,groups=groups,bias=False),
                         nn.BatchNorm2d(cout),nn.ReLU())


def spatial(cin,stride):
    return nn.Sequential(nn.Conv2d(cin,cin,3,stride,1,groups=cin,bias=False),
                         nn.BatchNorm2d(cin),nn.ReLU())


class DenseGrowth(nn.Module):
    def __init__(self,cin,growth):
        super().__init__()
        self.branch = nn.Sequential(spatial(cin,1),project(cin,growth))

    def forward(self,x):
        return torch.cat((x,self.branch(x)),1)


class Inverted(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.skip = stride==1 and cin==cout
        self.branch = nn.Sequential(project(cin,2*cin),spatial(2*cin,stride),
                                    nn.Conv2d(2*cin,cout,1,bias=False),nn.BatchNorm2d(cout))

    def forward(self,x):
        y = self.branch(x)
        return x+y if self.skip else y


class Butterfly(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.stride, self.extra = stride, cout-cin
        self.branch = nn.Sequential(spatial(cin,stride),project(cin,cin,4),nn.ChannelShuffle(4),
                                    nn.Conv2d(cin,cout,1,groups=4,bias=False),nn.BatchNorm2d(cout))

    def forward(self,x):
        y = self.branch(x)
        if self.stride==2:
            x = F.avg_pool2d(x,2)
        return F.relu(F.pad(x,(0,0,0,0,0,self.extra))+y)


class GhostBlock(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.stride, self.extra = stride, cout-cin
        self.primary = nn.Sequential(spatial(cin,stride),project(cin,cout//2))
        self.derived = spatial(cout//2,1)

    def forward(self,x):
        y = self.primary(x)
        if self.stride==2:
            x = F.avg_pool2d(x,2)
        return F.pad(x,(0,0,0,0,0,self.extra)) + torch.cat((y,self.derived(y)),1)


class PartialBlock(nn.Module):
    def __init__(self,cin,cout,stride):
        super().__init__()
        self.stride, self.extra, self.n = stride, cout-cin, cin//4
        self.conv = nn.Sequential(nn.Conv2d(self.n,self.n,3,padding=1,bias=False),
                                  nn.BatchNorm2d(self.n),nn.ReLU())
        self.mix = nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout))

    def forward(self,x):
        if self.stride==2:
            x = F.avg_pool2d(x,2)
        y = torch.cat((self.conv(x[:,:self.n]),x[:,self.n:]),1)
        return F.relu(F.pad(x,(0,0,0,0,0,self.extra))+self.mix(y))


def micro_model(widths,arch,groups):
    c = widths[0]
    layers = [nn.Conv2d(3,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.ReLU()]
    for i,w in enumerate(widths):
        stride = 2 if i else 1
        if arch=='dense':
            if i:
                layers.extend([nn.AvgPool2d(2),project(c,w)])
                c = w
            for _ in range(2):
                layers.append(DenseGrowth(c,w//2))
                c += w//2
        elif arch=='tied':
            layers.append(SepBlock(c,w,stride))
            first, second = SepBlock(w,w,1), SepBlock(w,w,1)
            second.pw = first.pw
            layers.extend([first,second])
            c = w
        else:
            block = {'inverted':Inverted,'butterfly':Butterfly,'ghost':GhostBlock,'partial':PartialBlock}[arch]
            layers.extend([block(c,w,stride),block(w,w,1)])
            c = w
    if arch=='inverted':
        layers.append(project(c,2*c))
        c *= 2
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),FactorHead(c,groups))


class AxisDW(nn.Module):
    def __init__(self, c, stride=1, radius=2):
        super().__init__()
        self.stride = stride
        self.v = nn.Parameter(torch.randn(c,1,5,1)*.18)
        self.h = nn.Parameter(torch.randn(c,1,1,radius+1)*.18)
        with torch.no_grad():
            self.v[:,:,2,0].add_(.55)
            self.h[..., -1].add_(.55)

    def forward(self, x):
        filt = self.v * torch.cat((self.h,self.h[...,:-1].flip(-1)),3)
        return F.conv2d(x, filt, stride=self.stride, padding=(2,self.h.size(3)-1), groups=x.size(1))


class AxisTiny(MirrorNet):
    def __init__(self, groups, kind):
        super().__init__(groups,alive=True)
        self.kind = kind
        self.stem[1] = AxialFilter()
        self.spatial = AxialFilter()
        if 'wide' in kind:
            self.stem[1] = AxisDW(8, radius=3)
        if 'echo' in kind:
            self.repeat_bn = nn.BatchNorm2d(8,affine=False)
            self.gain = nn.Parameter(torch.full((1,8,1,1),.3))
        if 'rms' in kind:
            self.blend = nn.Parameter(torch.zeros(8))
        if 'dual' in kind:
            self.slope = nn.Parameter(torch.full((8,),.12))
        if 'code' in kind:
            self.code_scale = nn.Parameter(torch.ones(4))
        self.spec = dict(kind=kind, widths=[8]*3, depths=[1,1+int('echo' in kind),1])

    def forward(self,x):
        x = F.max_pool2d(F.relu(self.stem_norm(self.stem(x))),2)
        maps = [x]
        for i,(bn,mix) in enumerate(zip(self.norms,self.mixes)):
            y = self.spatial(x)
            if hasattr(self,'slope'):
                y = F.relu(y) - self.slope.view(1,-1,1,1)*F.relu(-y)
            elif 'soft' in self.kind:
                y = F.silu(y)
            else:
                y = F.relu(y)
            x = F.relu(x+bn(mix(y)))
            if i==1 and hasattr(self,'repeat_bn'):
                x = F.relu(x+self.gain*self.repeat_bn(mix(F.relu(self.spatial(x)))))
            avg = F.avg_pool2d(x,2)
            if hasattr(self,'blend'):
                rms = (F.avg_pool2d(x.square(),2)+1e-6).sqrt()
                x = avg+self.blend.sigmoid().view(1,-1,1,1)*(rms-avg)
            elif 'split' in self.kind:
                x = torch.cat((avg[:,:4],F.max_pool2d(x[:,4:],2)),1)
            else:
                x = avg
            maps.append(x)
        return self.head(x,maps)


class AxisTen(nn.Module):
    def __init__(self,groups,kind):
        super().__init__()
        self.spec = dict(kind=kind,widths=[10,10,10],depths=[1,1,1])
        self.stem = nn.Sequential(nn.Conv2d(3,10,1,bias=False),AxisDW(10),
                                  nn.BatchNorm2d(10,affine=False),nn.ReLU(),nn.MaxPool2d(2))
        self.spatial = AxisDW(10)
        self.mix = nn.ModuleList(nn.Conv2d(10,10,1,bias=False) for _ in range(2))
        self.norm = nn.ModuleList(nn.BatchNorm2d(10,affine=False) for _ in range(3))
        self.stats = nn.ModuleList(nn.BatchNorm1d(30,affine=False) for _ in range(4))
        self.last = nn.BatchNorm1d(15,affine=False)
        self.group_weights = nn.Parameter(.25*torch.randn(20,15))
        self.class_weights = nn.Parameter(.4*torch.randn(100,3))
        self.gates = nn.Parameter(torch.zeros(4,2))
        self.register_buffer('groups',groups.clone())

    def forward(self,x):
        kind = self.spec['kind']
        x = self.stem(x)
        maps = [x]
        for i,bn in enumerate(self.norm):
            y = self.spatial(x)
            y = F.silu(y) if 'soft' in kind else F.leaky_relu(y,.1)
            y = F.relu(x+bn(self.mix[i%2](y)))
            x = F.avg_pool2d(y,2)
            if 'split' in kind:
                x = torch.cat((x[:,:5],F.max_pool2d(y[:,5:],2)),1)
            maps.append(x)
        w = self.class_weights
        g = self.group_weights[self.groups]
        z = torch.cat((w,w.square(),w*w.roll(1,1),w.pow(3),w.square()*w.roll(-1,1)),1)
        bottom = (x[:,:5,0]-x[:,:5,1]).mean(2)
        out = F.linear(self.last(torch.cat((x.mean((2,3)),bottom),1)),g+z)
        for i,(v,norm) in enumerate(zip(maps,self.stats)):
            top,low = v.chunk(2,dim=2)
            std,mean = torch.std_mean(v,dim=(2,3),unbiased=False)
            a,b = norm(torch.cat((mean,std,(top-low).mean((2,3))),1)).chunk(2,1)
            out = out+self.gates[i,0]*F.linear(a,(g+z).roll(i+1,1))
            out = out+self.gates[i,1]*F.linear(b,g.roll(2*i,1)*z)
        return out


class MicroPoint(nn.Module):
    def __init__(self,c):
        super().__init__()
        g = 4 if c%4==0 else 3
        assert c%g==0
        mid = g * ((c*3//2)//g)
        self.groups = 1
        self.net = nn.Sequential(nn.Conv2d(c,mid,1,groups=g,bias=False),
                                 nn.ChannelShuffle(g), nn.Conv2d(mid,c,1,groups=g,bias=False))

    def forward(self,x):
        return self.net(x)


class CodeHead(FactorHead):
    def forward(self,x):
        w = self.class_weights
        z = torch.tanh(w)
        fine = torch.cat((w,z*z.roll(1,1),z*z.roll(2,1)-z.square()),1)
        return F.linear(self.norm(x),self.group_weights[self.groups]+fine,self.bias)


class Reuse(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c)
        self.bn2 = nn.BatchNorm2d(c)
        self.adapter = None
        if kind=='adapt':
            rank = max(2,c//12)
            self.adapter = nn.Sequential(nn.Conv2d(c,rank,1,bias=False),nn.ReLU(),
                                         nn.Conv2d(rank,c,1,bias=False))

    def forward(self,x,kernels):
        y = F.relu(self.bn1(kernels.dw(x)))
        z = kernels.pw(y)
        if self.adapter is not None:
            z = z+self.adapter(y)
        return F.relu(x+self.bn2(z))


class SmallFactor(nn.Module):
    def __init__(self, spec, groups):
        super().__init__()
        self.spec = spec
        kind, widths, depths = spec['kind'], spec['widths'], spec['depths']
        c = widths[0]
        self.stem = nn.Sequential(nn.Conv2d(3,c,3,padding=1,bias=False),nn.BatchNorm2d(c),nn.ReLU())
        self.stages = nn.ModuleList()
        for i,(w,n) in enumerate(zip(widths,depths)):
            blocks = nn.ModuleList()
            for j in range(n):
                stride = 2 if i and j==0 else 1
                if j>=2 and kind in ('thrift','adapt'):
                    block = Reuse(c,kind)
                else:
                    block = SepBlock(c,w,stride)
                    if kind in ('axis','axgroup','hybrid') and (kind!='hybrid' or j):
                        block.dw = AxisDW(c,stride)
                    if kind=='micro' and j and i>0:
                        block.pw = MicroPoint(w)
                    if kind in ('axgroup','group') and i==2 and j:
                        block.pw = nn.Conv2d(w,w,1,groups=2,bias=False)
                blocks.append(block)
                c = w
            self.stages.append(blocks)
        self.head = (CodeHead if spec['nonlinear'] else FactorHead)(c,groups)

    def forward(self,x):
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                x = block(x,stage[1]) if isinstance(block,Reuse) else block(x)
        if self.spec['pool']=='rms':
            x = (x.square().mean((2,3))+1e-6).sqrt()
        else:
            x = x.mean((2,3))
        return self.head(x)


def search_model(budget,arch,groups):
    if budget==1000:
        if arch.startswith('v2_ten'):
            return AxisTen(groups,arch.split('_')[1])
        return AxisTiny(groups,arch.split('_')[1])
    _,kind,shape,depth,head,pool = arch.split('_')
    spec = dict(kind=kind,widths=list(map(int,shape.split('x'))),depths=list(map(int,depth)),
                nonlinear=head=='nl',pool=pool)
    return SmallFactor(spec,groups)


def hierarchical(scores,y,group_order,group_ids,within_ids):
    z = scores[:,group_order].reshape(-1,20,5)
    g = group_ids[y]
    coarse = F.cross_entropy(z.logsumexp(2),g)
    local = F.cross_entropy(z[torch.arange(y.numel(),device=y.device),g],within_ids[y])
    return .85*coarse+1.15*local


def build(budget, arch, groups):
    if budget==2000 and arch=='mentor14':
        import runpy
        return runpy.run_path(str(ROOT/'axis_models.py'))['build'](
            'a3_axis_14_3_3_55_21_7_relu_base_poly',groups)
    if budget==1000 and arch.startswith('xkd_'):
        return build(1000,{'axial':'axial','code':'v2_code'}[arch.split('_')[1]],groups)
    if arch.startswith('a3_') and budget==1000:
        import runpy
        return runpy.run_path(str(ROOT/'axis_models.py'))['build'](arch,groups)
    if arch.startswith('v2_'):
        return search_model(budget,arch,groups)
    if budget == 1000:
        if arch=='moment':
            return MomentMirror(groups)
        if arch=='axial':
            model = MirrorNet(groups,alive=True)
            model.stem[1] = AxialFilter()
            model.spatial = AxialFilter()
            return model
        if arch == 'contrast':
            return ContrastMirror(groups)
        if arch == 'mirror':
            return MirrorNet(groups, alive=True)
    if budget in WIDTHS:
        if arch in NEW_WIDTHS[budget]:
            return micro_model(NEW_WIDTHS[budget][arch],arch,groups)
        if arch == 'group222':
            return MultiScaleFactor(GROUP_WIDTHS[budget], (2,2,2), groups, False, grouped=True)
        depth = arch.removeprefix('ms')
        widths = WIDTHS[budget][depth]
        return MultiScaleFactor(widths, tuple(map(int, depth)), groups, arch.startswith('ms'))
    if arch == 'sep' and budget in (50000, 100000):
        return SepNet(25 if budget == 50000 else 37, 3)
    raise ValueError((budget, arch))


@contextlib.contextmanager
def exclusive_lock(filename):
    path = ROOT.parent / "queue_logs" / filename
    path.parent.mkdir(exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise SystemExit(75)
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(75)
        yield


def atomic(path, write):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    for delay in (0.05, 0.1, 0.25, 0.5, 1.0):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(temp, path)


def save_history(folder, history):
    if history:
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
        atomic(folder / "history.csv", lambda out: out.write(buf.getvalue().encode()))


def rng_state():
    engine, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(engine, keys.tolist(), pos, gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    engine, keys, pos, gauss, cached = state["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * progress))


CACHE = PROJECT / "DINO_transfer"
CACHE_ID = "099c40e5501d9a65848a29f515c09d1cfe78a279f26a703c261ab967698006a0"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def views(pixels, coordinates):
    n = len(pixels)
    top, left, flip = coordinates.long().unbind(1)
    steps = torch.arange(32, device=pixels.device)
    y = top[:, None] + steps - 4
    x = left[:, None] + torch.where(flip[:, None].bool(), 31 - steps, steps) - 4
    y = 31 - (31 - y.abs()).abs()
    x = 31 - (31 - x.abs()).abs()
    return pixels.permute(0, 2, 3, 1)[torch.arange(n, device=x.device)[:, None, None],
                                      y[:, :, None], x[:, None, :]].permute(0, 3, 1, 2)


def check_cache(raw):
    checksums = CACHE / "SHA256SUMS.txt"
    if sha256(checksums) != CACHE_ID:
        raise ValueError("unknown DINO export")
    files = checksums.read_text(encoding="utf-8").splitlines()
    for entry in files:
        digest, name = entry.split("  ", 1)
        if sha256(CACHE / name) != digest:
            raise ValueError(f"checksum mismatch {name}")
    folder = CACHE / "cache"
    manifest = json.loads((folder / 'manifest.json').read_text())
    cfg = json.loads((CACHE / 'transfer.json').read_text())
    selected = json.loads((CACHE / 'teacher/selected.json').read_text())
    if (manifest['model'], manifest['count'], manifest['shard_size'], manifest['split_seed']) != ('dinov2_vitl14',32,3000,42):
        raise ValueError("unexpected teacher or split")
    if manifest['head_sha256'] != selected['head_sha256'] or manifest['weights_sha256'] != selected['config']['backbone_sha256']:
        raise ValueError('teacher provenance mismatch')
    with (DATA / 'meta').open('rb') as handle:
        names = [s.decode() for s in pickle.load(handle, encoding='bytes')[b'fine_label_names']]
    if names != manifest['classes'] or sha256(DATA/'train') != manifest['dataset_sha256'] or sha256(DATA/'meta') != cfg['meta_sha256']:
        raise ValueError("CIFAR files or label order mismatch")
    pixels, _, train, val, _ = raw
    train_ids = torch.load(folder/'train_ids.pt', weights_only=True, map_location='cpu')
    if not torch.equal(train_ids,torch.from_numpy(train)) or np.intersect1d(train,val).size or len(np.unique(train)) != 45000:
        raise ValueError('split mismatch')
    logits = torch.empty((32,45000,100), dtype=torch.float16)
    coords = torch.empty((32,45000,3), dtype=torch.uint8)
    for view in range(32):
        for start in range(0,45000,3000):
            file = folder / f'view{view:02d}_{start:05d}.pt'
            item = torch.load(file, weights_only=True, map_location='cpu')
            part = slice(start, start+3000)
            c, z = item['coords'], item['logits']
            if (not torch.equal(item['ids'],train_ids[part]) or c.dtype != torch.uint8 or
                    c.shape != (3000,3) or z.shape != (3000,100) or z.dtype != torch.float16 or
                    c[:,:2].max() > 8 or c[:,2].max() > 1 or not torch.isfinite(z).all() or
                    (z.amax(1) == z.amin(1)).any()):
                raise ValueError(f'invalid shard {file}')
            coords[view,part], logits[view,part] = c, z
    if not torch.all(coords[0] == torch.tensor([4,4,0])):
        raise ValueError('nonidentity view zero')
    triples = torch.cartesian_prod(torch.arange(9), torch.arange(9), torch.arange(2))
    sample = pixels[train[:len(triples)]]
    padded = np.pad(sample,((0,0),(0,0),(4,4),(4,4)),mode='reflect')
    expected = []
    for x, (top,left,flip) in zip(padded, triples.tolist()):
        crop = x[:,top:top+32,left:left+32]
        expected.append(crop[:,:,::-1] if flip else crop)
    if not np.array_equal(views(torch.from_numpy(sample),triples).numpy(),np.stack(expected)):
        raise ValueError('crop/flip mismatch')
    print(f'CACHE OK files={len(files)} shards=480 train=45000 val=5000 classes=100 '
          f'views=32 finite_logits={logits.numel()} replay=162/162 sha256={CACHE_ID}', flush=True)
    return dict(coords=coords, logits=logits, mean=cfg['student_mean'], std=cfg['student_std'])


def objective(predictions, y, soft, alpha, temperature, method, q=0., mix=None):
    scores = predictions.float()
    if method in ('dynamic','axial_tune_dyn'):
        loss = F.cross_entropy(scores,y,reduction='none')
        return (-torch.expm1(-q*loss)/q).mean() if q>0 else loss.mean()
    if method in ('gce05','axial_gce','final05'):
        probability = scores.softmax(1).gather(1, y[:, None])
        return (2 * (1 - probability.clamp_min(1e-6).sqrt())).mean()
    ce = F.cross_entropy(scores,y)
    if mix is not None:
        other,share = mix
        ce = share*ce+(1-share)*F.cross_entropy(scores,y[other])
    if not alpha:
        return ce
    teacher = soft.float()
    if method == 'std':
        def standardize(z):
            return (z-z.mean(1,keepdim=True)) / z.std(1,keepdim=True,unbiased=False).clamp_min(1e-5)
        scores, teacher = standardize(scores), standardize(teacher)
    s, t = scores / temperature, teacher / temperature
    if method == 'dkd':
        mask = F.one_hot(y, 100).bool()
        def binary(z):
            return torch.stack([z[mask], torch.logsumexp(z.masked_fill(mask, -torch.inf),1)],1)
        target = F.kl_div(binary(s).log_softmax(1), binary(t).softmax(1), reduction='batchmean')
        rest = F.kl_div(s[~mask].view(-1,99).log_softmax(1), t[~mask].view(-1,99).softmax(1),
                        reduction='batchmean')
        kd = target + 2 * rest
    else:
        kd = F.kl_div(s.log_softmax(1), t.softmax(1), reduction='batchmean')
    return (1-alpha)*ce + alpha*temperature**2*kd


@torch.inference_mode()
def validate(model, data, amp, chunk):
    model.eval()
    counts = torch.zeros(2, device='cuda', dtype=torch.long)
    for ids in data['val'].split(chunk):
        x = normalize(data['images'][ids], data)
        with torch.autocast('cuda', enabled=amp):
            scores = model(x)
        if not scores.isfinite().all():
            raise FloatingPointError('nonfinite validation logits')
        y = data['labels'][ids]
        counts[0] += scores.argmax(1).eq(y).sum()
        counts[1] += scores.topk(5).indices.eq(y[:,None]).any(1).sum()
    return [round(100 * v / len(data['val']), 2) for v in counts.tolist()]


def verify_input_stats(ck, data):
    for key in ('mean','std'):
        reference = torch.as_tensor(ck[key],device='cuda').reshape(1,3,1,1)
        if not torch.allclose(data[key],reference,atol=1e-6,rtol=0):
            raise ValueError(f'normalization mismatch: {key}')


def local_teacher(budget,groups,data):
    teacher_budget = TEACHER_FOR[budget]
    path,params,epoch,score,digest = TEACHERS[teacher_budget]
    if sha256(PROJECT/path)!=digest:
        raise ValueError(f'teacher hash mismatch: {path}')
    ck = torch.load(PROJECT/path,map_location='cpu',weights_only=True)
    if (ck['params'],ck['seed'],ck['epoch'],ck['val_single'])!=(params,42,epoch,score):
        raise ValueError('teacher metadata mismatch')
    verify_input_stats(ck,data)
    if teacher_budget==10000:
        net = build(10000,'222',groups)
        flat = nn.Sequential(*net.stem,*(b for stage in net.stages for b in stage),
                             nn.AdaptiveAvgPool2d(1),nn.Flatten(),net.head)
        flat.load_state_dict({k.removeprefix('net.'):v for k,v in ck['state_dict'].items()},strict=True)
        if not torch.equal(net.head.groups,groups):
            raise ValueError('class group mismatch')
    else:
        net = SepNet(25 if teacher_budget==50000 else 91,3)
        net.load_state_dict(ck['state_dict'],strict=True)
    net = net.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    if sum(p.numel() for p in net.parameters())!=params:
        raise ValueError('teacher parameter mismatch')
    val,top5 = validate(net,data,teacher_budget>=50000,128)
    if abs(val-score)>.12:
        raise ValueError(f'teacher validation {val} vs {score}')
    return net,dict(file=path,sha256=digest,params=params,epoch=epoch,seed=42,
                    val_single=val,val_top5=top5,amp=teacher_budget>=50000)


def tiny_source(model,data,seed,arch):
    folder = OUT/f'p1k_{arch}_e300_s{seed}'
    path = folder/'best.pt'
    result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    ck = torch.load(path,map_location='cpu',weights_only=True)
    cfg = ck['config']
    if (ck['seed'],ck['params'],cfg['arch'],cfg['epochs'],cfg['alpha'],cfg['method'],
        cfg['split_seed'],cfg['augmentation'],ck['epoch'],ck['val_single'])!=(
            seed,992 if arch=='axial' else 960,arch,300,0.,'kd',42,'weak',result['best_epoch'],result['val_single']):
        raise ValueError('1K CE stage mismatch')
    verify_input_stats(ck,data)
    model.load_state_dict(ck['state_dict'],strict=True)
    val,top5 = validate(model,data,False,128)
    if abs(val-ck['val_single'])>.1:
        raise ValueError('1K validation mismatch')
    return dict(file=path.relative_to(PROJECT).as_posix(),sha256=sha256(path),epoch=ck['epoch'],
                seed=seed,val_single=val,val_top5=top5)


def load_gce_source(model, data):
    if sha256(GCE_SOURCE) != GCE_SHA256:
        raise ValueError('unexpected first-stage weights')
    source = torch.load(GCE_SOURCE, map_location='cpu', weights_only=True)
    if (source['config']['epochs'], source['epoch'], source['seed'], source['params']) != (900,706,42,4937):
        raise ValueError('invalid GCE starting point')
    flat = nn.Sequential(*model.stem, *(block for stage in model.stages for block in stage),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), model.head)
    flat.load_state_dict({k.removeprefix('net.'): v for k,v in source['state_dict'].items()}, strict=True)
    val, top5 = validate(model, data, False, 128)
    if abs(val - source['val_single']) > .1:
        raise ValueError(f'GCE source validation mismatch {val}')
    return dict(file=GCE_SOURCE.relative_to(PROJECT).as_posix(), sha256=GCE_SHA256,
                epoch=source['epoch'], val_single=val, val_top5=top5)


def training_batch(rows, data, cache, use_teacher, strong=False, mixup=False):
    ids = data['train'][rows]
    x = data['images'][ids]
    soft = None
    mix = None
    if strong:
        n = len(x)
        top,left = torch.randint(9,(2,n),device=x.device)
        flip = (torch.rand(n,device=x.device)<.5).long()
        x = normalize(views(x,torch.stack((top,left,flip),dim=1)),data)
        if mixup:
            other = torch.randperm(n,device=x.device)
            share = torch.distributions.Beta(.4,.4).sample().item()
            x = share*x+(1-share)*x[other]
            mix = (other,share)
    elif cache is not None:
        view = torch.randint(32, (len(ids),), device='cuda')
        x = views(x, cache['coords'][view,rows])
        if use_teacher:
            soft = cache['logits'][view,rows]
        x = normalize(x, data)
    else:
        x = shift(normalize(x, data))
    return x.contiguous(memory_format=torch.channels_last), data['labels'][ids], soft, mix


def configure_cache(cache, data):
    for key in ('mean','std'):
        expected = torch.tensor(cache[key], device='cuda').view(1,3,1,1)
        if not torch.allclose(expected, data[key], atol=1e-6, rtol=0):
            raise ValueError('normalization disagreement')
        data[key] = expected
    for key in ('coords','logits'):
        cache[key] = cache[key].cuda()


def make_optimizer(model, large, lr):
    groups = [dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=0.0005 if large else 0.001),
              dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)]
    if large:
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True)
    return torch.optim.AdamW(groups, lr=lr)


MENTOR = 'teacher2k_mentor14_e150_s42'


def compact_teacher(size,groups,data):
    if size=='5':
        path=PROJECT/'param_study/p5k/seed42/best.pt'
        digest='ed843eb7fc6a4d894506ecc09f751a26ba3c1838189de21d12b13581650c099f'
        expect=(4937,40,43.26)
    elif size=='2':
        path=OUT/MENTOR/'best.pt'
        record=json.loads((path.parent/'result.json').read_text(encoding='utf8'))
        digest=record['sha256']
        expect=(1982,record['best_epoch'],record['val_single'])
    else:
        raise ValueError('invalid teacher size')
    if sha256(path)!=digest:
        raise ValueError('teacher fingerprint changed')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if (ck['params'],ck['epoch'],ck['val_single'])!=expect or ck['seed']!=42:
        raise ValueError('teacher metadata mismatch')
    verify_input_stats(ck,data)
    if size=='5':
        net=build(5000,'222',groups)
        flat=nn.Sequential(*net.stem,*(b for stage in net.stages for b in stage),
                           nn.AdaptiveAvgPool2d(1),nn.Flatten(),net.head)
        flat.load_state_dict({k.removeprefix('net.'):v for k,v in ck['state_dict'].items()},strict=True)
    else:
        net=build(2000,'mentor14',groups)
        net.load_state_dict(ck['state_dict'],strict=True)
    if sum(p.numel() for p in net.parameters())!=expect[0]:
        raise ValueError('teacher parameter mismatch')
    if any(not torch.equal(v,groups) for k,v in net.named_buffers() if k.split('.')[-1]=='groups'):
        raise ValueError('superclass mapping mismatch')
    net=net.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    measured,_=validate(net,data,False,128)
    if abs(measured-expect[2])>.101:
        raise ValueError(f'teacher validation {measured} vs {expect[2]}')
    return net,dict(teacher=path.relative_to(PROJECT).as_posix(),teacher_sha256=digest,
                    teacher_params=expect[0],teacher_val=measured,teacher_amp=False)


def compact_kd(logits,y,teacher,order,mode,alpha,temperature):
    ce=F.cross_entropy(logits,y)
    def softened(scores):
        s=scores.float()/temperature
        if mode=='g':
            s=s[:,order].reshape(-1,20,5).logsumexp(2)
        return s.log_softmax(1)
    kl=F.kl_div(softened(logits),softened(teacher),log_target=True,reduction='batchmean')
    return (1-alpha)*ce+alpha*temperature**2*kl


def run(args):
    mentor=(args.name,args.budget,args.arch,args.epochs,args.seed,args.method)==(MENTOR,2000,'mentor14',150,42,'kd')
    if (args.budget!=1000 and not mentor) or args.cached or args.local or args.alpha:
        raise ValueError('Only 1K students and the specified 2K teacher are enabled')
    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / 'last.pt', folder / 'best.pt'
    if (folder / 'result.json').exists():
        return
    if not last.exists() and (best.exists() or (folder / 'history.csv').exists()):
        raise RuntimeError('missing last.pt, refusing to overwrite an existing run')

    def say(message):
        line = datetime.now(TZ).isoformat(timespec='seconds') + ' ' + message
        print(line, flush=True)
        with (folder / 'log.txt').open('a', encoding='utf-8') as handle:
            print(line, file=handle)

    if PAUSE.exists() or datetime.now(TZ) >= TRAIN_STOP:
        raise SystemExit(76)
    free, total_vram = torch.cuda.mem_get_info()
    if free < 2800 * 1024**2:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(min(0.72, (free-1100*1024**2)/total_vram))
    raw = dataset()
    cache = check_cache(raw) if args.cached else None
    data = load_data(raw)
    if cache is not None:
        configure_cache(cache, data)
    train(args, folder, data, cache, raw[-1], say)


def train(args, folder, data, cache, groups, say):
    budget, arch, epochs, seed = args.budget, args.arch, args.epochs, args.seed
    last, best = folder / 'last.pt', folder / 'best.pt'
    torch.manual_seed(seed)
    model = build(budget, arch, groups).to('cuda', memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0 < params <= budget or not all(p.is_cuda for p in model.parameters()):
        raise ValueError(f'bad model {params}/{budget}')
    large = budget >= 50000
    batch = 128 if large else 256
    amp = large
    lr = 0.05 if large else (0.003 if budget == 1000 else 0.005)
    config = dict(arch=arch, budget=budget, epochs=epochs, seed=seed, split_seed=42, batch=batch,
                  lr=lr, amp=amp, optimizer='SGD Nesterov' if large else 'AdamW',
                  wd=0.0005 if large else 0.001, warmup=int(large), alpha=args.alpha,
                  temperature=args.temperature, method=args.method, cache=CACHE_ID if args.cached else None,
                  teacher='dinov2_vitl14' if args.alpha else None,
                  augmentation='cached32' if args.cached else 'weak',
                  widths=WIDTHS.get(budget, {}).get(arch.removeprefix('ms')))
    if arch == 'group222':
        config.update(widths=GROUP_WIDTHS[budget], last_pointwise_groups=2, shuffle=True)
    if arch in NEW_WIDTHS.get(budget,{}):
        config.update(widths=NEW_WIDTHS[budget][arch])
    if args.method in ('dynamic','axial_tune_dyn'):
        config.update(q_schedule='CE through 10%, cosine ramp to q=0.65 at 80%, then constant')
    if arch.startswith('v2_'):
        config.update(spec=model.spec,widths=model.spec['widths'])
    if arch.startswith('a3_'):
        config.update(spec=model.spec,widths=[model.c]*3,depths=list(model.steps))
        if any(not p.requires_grad for p in model.parameters()):
            raise ValueError('unaccounted parameters')
    if args.method=='hier':
        ids = groups.cuda()
        order = ids.argsort(stable=True)
        assert torch.equal(ids[order],torch.arange(20,device='cuda').repeat_interleave(5))
        hierarchy = order,ids,order.argsort()%5
        config.update(coarse=.85,within=1.15)
    teacher = None
    distill=arch.startswith('xkd_') and args.method=='kd'
    if arch=='mentor14':
        if params!=1982:raise ValueError('unexpected teacher size')
        config.update(role='training_only_teacher',widths=[14]*3,spec=model.spec)
    if distill:
        _,pupil,size,recipe=arch.split('_')
        mode=recipe[0]
        if mode not in ('f','g','d') or recipe[1:] not in ('10','25','30'):
            raise ValueError('unknown distillation recipe')
        order=groups.cuda().argsort(stable=True)
        if not torch.equal(groups.cuda()[order],torch.arange(20,device='cuda').repeat_interleave(5)):
            raise ValueError('superclass split mismatch')
        teacher,details=compact_teacher(size,groups,data)
        config.update(**details,student=pupil,alpha=int(recipe[1:])/100,temperature=2.,
                      targets='coarse20' if mode=='g' else 'fine100',
                      decay='cosine_to_zero' if mode=='d' else 'constant')
        say(f'Frozen teacher verified {details}')
    if args.local:
        config.update(teacher=None,augmentation='strong' if large else 'weak',
                      mixup_beta=.4 if args.mixup else None)
        if args.alpha:
            teacher,details = local_teacher(budget,groups,data)
            config.update(teacher=details['file'],teacher_sha256=details['sha256'],
                          teacher_amp=details['amp'])
            say(f'Single teacher verified {details}')
    opt = make_optimizer(model, large, lr)
    scaler = torch.amp.GradScaler('cuda', enabled=amp, init_scale=4096.)
    steps = math.ceil(len(data['train']) / batch)
    schedule = dict(next_step=0, total_steps=steps*epochs, warmup_steps=steps*int(large))
    torch.manual_seed(seed + 10000)
    np.random.seed(seed)
    random.seed(seed)
    epoch, best_epoch, best_val, history = 0, 0, -1., []
    origin = None
    if args.method in ('axial_gce','axial_tune_dyn'):
        source = OUT/f'p1k_{arch}_e300_s{seed}'/'best.pt'
        config.update(source_sha256=sha256(source))
        if args.method=='axial_gce':
            config['q'] = .5
        if not last.exists():
            origin = tiny_source(model,data,seed,arch)
            say(f'{arch} GCE from {origin}')
    if args.method=='final05':
        parent = args.name.rsplit('_g05e',1)[0]
        parent_path = OUT/parent
        source = parent_path/'best.pt'
        record = json.loads((parent_path/'result.json').read_text(encoding='utf8'))
        config.update(q=.5,source_sha256=sha256(source),parent=parent)
        if not last.exists():
            ck = torch.load(source,map_location='cpu',weights_only=True)
            base = ck['config']
            if (base['arch'],base['budget'],base['seed'],base['split_seed'],ck['params'],ck['epoch'],ck['val_single']) != (
                arch,budget,seed,42,params,record['best_epoch'],record['val_single']) or base['method'] not in ('hier','kd','dynamic') or (base['alpha'] and not arch.startswith('xkd_')):
                raise ValueError('invalid GCE parent')
            verify_input_stats(ck,data)
            model.load_state_dict(ck['state_dict'],strict=True)
            val,top = validate(model,data,False,128)
            if abs(val-ck['val_single'])>.1:
                raise ValueError('source reload mismatch')
            origin = dict(file=source.relative_to(PROJECT).as_posix(),sha256=config['source_sha256'],
                          epoch=ck['epoch'],seed=seed,val_single=val,val_top5=top)
            say(f'Fixed GCE q=0.5 from {origin}')
    if args.method == 'gce05':
        config.update(q=0.5, source_sha256=GCE_SHA256)
        if not last.exists():
            origin = load_gce_source(model, data)
            say(f'GCE from {origin}')
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location='cpu')
        origin = saved.get('origin')
        epoch = saved['epoch']
        schedule['next_step'] = epoch * steps
        if saved['config'] != config or saved['scheduler'] != schedule or saved['params'] != params:
            raise ValueError('resume mismatch')
        model.load_state_dict(saved['state_dict'])
        opt.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        best_val, best_epoch, history = saved['best_val'], saved['best_epoch'], saved['history']
        if epoch == best_epoch:
            atomic(best, lambda f: torch.save(saved,f))
        save_history(folder,history)
        restore_rng(saved['rng'])
        del saved
    say(f'{args.name} device={next(model.parameters()).device} params={params}/{budget} '
        f'resume={epoch} config={json.dumps(config)}')
    first = epoch + 1
    chunk = 32 if args.low_memory else 128
    for epoch in range(first,epochs+1):
        start = time.monotonic()
        phase = min(1.,max(0.,((epoch-1)/max(1,epochs-1)-.1)/.7))
        q = .325*(1-math.cos(math.pi*phase)) if args.method in ('dynamic','axial_tune_dyn') else 0.
        model.train()
        total_loss = torch.zeros((), device='cuda')
        probe = next(model.parameters())
        before = probe.detach().clone()
        for rows in torch.randperm(len(data['train']), device='cuda').split(batch):
            factor = lr_factor(schedule['next_step'], schedule['total_steps'], schedule['warmup_steps'])
            for group in opt.param_groups:
                group['lr'] = lr * factor
            x, y, target, mix = training_batch(rows,data,cache,args.alpha>0,
                                                strong=args.local and large,mixup=args.mixup)
            if teacher is not None:
                with torch.no_grad(),torch.autocast('cuda',enabled=config['teacher_amp']):
                    target = teacher(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', enabled=amp):
                predictions = model(x)
            if distill:
                weight=config['alpha']
                if mode=='d':
                    weight*=.5*(1+math.cos(math.pi*(epoch-1)/max(1,epochs-1)))
                loss=compact_kd(predictions,y,target,order,mode,weight,config['temperature'])
            elif args.method=='hier':
                loss = hierarchical(predictions.float(),y,*hierarchy)
            else:
                loss = objective(predictions, y, target, args.alpha, args.temperature, args.method,q,mix)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.detach()
            schedule['next_step'] += 1
        delta = (probe.detach()-before).abs().max().item()
        if not math.isfinite(delta) or delta <= 0:
            raise FloatingPointError('invalid weight change')
        val, top5 = validate(model, data, amp, chunk)
        if val > best_val:
            best_val, best_epoch = val, epoch
        seconds = time.monotonic()-start
        row = dict(epoch=epoch, train_loss=round(total_loss.item()/steps,6), val_single=val,
                   val_top5=top5, seconds=round(seconds,3), lr=lr*factor, max_delta=delta)
        if args.method in ('dynamic','axial_tune_dyn'):
            row['q'] = q
        history.append(row)
        snapshot = dict(epoch=epoch, params=params, config=config, seed=seed, val_single=val, origin=origin,
                        best_val=best_val, best_epoch=best_epoch, history=history, state_dict=model.state_dict(),
                        optimizer=opt.state_dict(), scheduler=schedule, scaler=scaler.state_dict(), rng=rng_state(),
                        mean=data['mean'].flatten().tolist(), std=data['std'].flatten().tolist())
        atomic(last, lambda f: torch.save(snapshot,f))
        if best_epoch == epoch:
            atomic(best, lambda f: torch.save(snapshot,f))
        save_history(folder,history)
        eta = np.median([r['seconds'] for r in history[-5:]]) * (epochs-epoch) / 60
        say(f"epoch {epoch}/{epochs} loss={row['train_loss']} val={val}% top5={top5}% best={best_val}% "
            f"delta={delta:.6g} time={seconds:.1f}s ETA={eta:.1f}min")
        if epoch < epochs and (PAUSE.exists() or datetime.now(TZ)>=TRAIN_STOP):
            say('Paused at epoch boundary, last.pt saved')
            raise SystemExit(76)
    winner = torch.load(best, weights_only=True, map_location='cpu')
    model.load_state_dict(winner['state_dict'])
    val, top5 = validate(model, data, amp, chunk)
    if abs(val-best_val) > 0.1 or winner['epoch'] != best_epoch:
        raise RuntimeError('best.pt validation mismatch')
    result = dict(name=args.name, budget=budget, seed=seed, params=params, config=config,
                  best_epoch=best_epoch, val_single=best_val, val_reloaded=val, val_top5=top5,
                  test_single=None, minutes=sum(r['seconds'] for r in history)/60)
    if origin:
        result.update(origin=origin, gain_pp=round(best_val-origin['val_single'], 2))
    result['sha256']=sha256(best)
    atomic(folder/'result.json', lambda f: f.write(json.dumps(result,indent=2).encode()))
    say(f'DONE {args.name} best={best_val} epoch={best_epoch}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--budget', type=int, required=True)
    parser.add_argument('--arch', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--mixup',action='store_true')
    parser.add_argument('--alpha', type=float, default=0.)
    parser.add_argument('--temperature', type=float, default=4.)
    parser.add_argument('--method', choices=['kd','std','dkd','gce05','dynamic','axial_gce','axial_tune_dyn','hier','final05'], default='kd')
    parser.add_argument('--low-memory', action='store_true')
    args = parser.parse_args()
    handoff = PROJECT/'queue_logs'/'sunday_handoff.json'
    if handoff.exists() and os.getppid()==json.loads(handoff.read_text(encoding='utf-8-sig'))['pid']:
        (PROJECT/'queue_logs'/'sunday.pause').touch()
        raise SystemExit(76)
    if not args.name.replace('_','').isalnum() or args.epochs < 1 or not 0 <= args.alpha <= 1 or args.temperature <= 0:
        parser.error('invalid job')
    if args.method in ('final05','hier') or args.arch.startswith('v2_'):
        if args.budget not in (1000,5000,10000) or args.cached or args.local or args.alpha:
            parser.error('small search requires a single student and train split')
        if args.method=='final05' and not args.name.endswith('_g05e'+str(args.epochs)):
            parser.error('missing parent name')
    if args.local and (args.cached or args.method!='kd' or args.budget not in TEACHER_FOR
                       or args.temperature!=2 or args.alpha not in (0,.25,.5,.9)):
        parser.error('invalid local KD recipe')
    if args.mixup and (not args.local or args.budget<50000):
        parser.error('MixUp requires a local large model')
    if (args.alpha or args.budget>=50000) and not (args.cached or args.local):
        parser.error('teacher source or explicit control required')
    if args.method in ('axial_gce','axial_tune_dyn') and (
            (args.budget,args.cached,args.epochs)!=(1000,False,200) or args.arch not in ('mirror','axial')):
        parser.error('1K GCE needs 200 epochs from a completed CE run')
    if args.epochs >= 1200:
        parser.error('Sunday schedule excludes runs of 1200+ epochs')
    if args.method == 'gce05' and (args.budget,args.arch,args.seed,args.cached,args.epochs) != (5000,'222',42,False,50):
        parser.error('GCE requires 5K 222 seed 42, 50 epochs without a teacher')
    if args.method in ('dynamic','axial_tune_dyn') and (args.budget!=1000 or args.cached):
        parser.error('dynamic GCE requires a 1K student without KD')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    with exclusive_lock('cuda0.worker.lock'), exclusive_lock('cuda0.large.lock'), exclusive_lock(args.name + '.lock'):
        try:
            run(args)
        except torch.cuda.OutOfMemoryError:
            import traceback
            traceback.print_exc()
            raise SystemExit(77)


if __name__ == '__main__':
    main()

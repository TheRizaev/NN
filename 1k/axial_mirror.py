import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent


class AxialFilter(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.channels = channels
        self.vertical = nn.Parameter(torch.zeros(channels, 1, 5, 1))
        self.horizontal = nn.Parameter(torch.zeros(channels, 1, 1, 3))

    def forward(self, x):
        h = self.horizontal
        kernel = self.vertical * torch.cat((h, h[..., :2].flip(-1)), dim=-1)
        return F.conv2d(x, kernel, padding=2, groups=self.channels)


class AxialMirror(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 1, bias=False), AxialFilter())
        self.spatial = AxialFilter()
        self.mixes = nn.ModuleList(nn.Conv2d(8, 8, 1, bias=False) for _ in range(3))

        self.stem_norm = nn.BatchNorm2d(8, affine=False)
        self.norms = nn.ModuleList(nn.BatchNorm2d(8, affine=False) for _ in range(3))

        self.group_weights = nn.Parameter(torch.zeros(20, 12))
        self.class_weights = nn.Parameter(torch.zeros(100, 4))
        self.gates = nn.Parameter(torch.zeros(4, 2))
        self.output_norm = nn.BatchNorm1d(12, affine=False)
        self.stats = nn.ModuleList(nn.BatchNorm1d(24, affine=False) for _ in range(4))
        self.register_buffer("groups", groups.clone())

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.stem_norm(self.stem(x))), 2)
        maps = [x]
        for norm, mix in zip(self.norms, self.mixes):
            x = F.avg_pool2d(F.relu(x + norm(mix(F.relu(self.spatial(x))))), 2)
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


def read(split):
    with open(HERE.parent / "cifar-100-python" / split, "rb") as f:
        return pickle.load(f, encoding="bytes")


if __name__ == "__main__":
    test, meta = read("test"), read("meta")
    names = [n.decode() for n in meta[b"fine_label_names"]]
    fine, coarse = np.asarray(test[b"fine_labels"]), np.asarray(test[b"coarse_labels"])
    groups = np.empty(100, dtype=np.int64)
    groups[fine] = coarse
    pixels = torch.from_numpy(test[b"data"].reshape(-1, 3, 32, 32))
    labels = torch.as_tensor(fine)

    ck = torch.load(HERE.parent / "weights" / "1k.pt", map_location="cpu", weights_only=True)
    model = AxialMirror(torch.from_numpy(groups))
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    print(model, "\n")
    print("Обучаемые параметры:")
    for n, p in model.named_parameters():
        print(f"  {n:<20} {'×'.join(map(str, p.shape)):<10} {p.numel():>4}")
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  {'ИТОГО':<20} {'':<10} {total:>4}  (лимит 1000)\n")

    mean = torch.tensor(ck["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(ck["std"]).view(1, 3, 1, 1)
    with torch.inference_mode():
        logits = torch.cat([model(pixels[i:i + 1000].float().div(255).sub(mean).div(std))
                            for i in range(0, len(pixels), 1000)])
    pred = logits.argmax(1)
    top5 = logits.topk(5, dim=1).indices
    in5 = top5.eq(labels[:, None]).any(1)
    print(f"Тест: top-1 {pred.eq(labels).float().mean().item() * 100:.2f}%, "
          f"top-5 {in5.float().mean().item() * 100:.2f}% из 10 000 (в отчёте 23,00%)\n")
    print("Первые 10 картинок теста (три самых вероятных ответа модели):")
    for i in range(10):
        guess = ", ".join(names[k] for k in top5[i, :3].tolist())
        mark = "верно" if pred[i] == labels[i] else ("в top-5" if in5[i] else "мимо")
        print(f"  {i:>2}: на картинке {names[labels[i]]:<12} модель: {guess:<38} {mark}")

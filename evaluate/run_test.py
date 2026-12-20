import importlib.util
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "core"))
ORDER = ["1k", "5k", "10k", "50k", "100k", "500k", "1m"]


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "core" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_test():
    with open(ROOT / "cifar-100-python" / "test", "rb") as f:
        raw = pickle.load(f, encoding="bytes")
    pixels = torch.from_numpy(raw[b"data"].reshape(-1, 3, 32, 32))
    fine = np.asarray(raw[b"fine_labels"])
    coarse = np.asarray(raw[b"coarse_labels"])
    groups = np.empty(100, dtype=np.int64)
    groups[fine] = coarse
    return pixels, torch.as_tensor(fine), torch.from_numpy(groups)


def build(ck, groups, small, sep):
    if ck["family"] == "small":
        return small.build(ck["budget"], ck["arch"], groups)
    width, depth = ck["arch"]
    return sep.SepNet(width, depth)


@torch.inference_mode()
def accuracy(net, pixels, labels, mean, std, device, batch=500):
    top1 = top5 = 0
    for i in range(0, len(pixels), batch):
        x = pixels[i:i + batch].to(device).float().div_(255).sub_(mean).div_(std)
        logits = net(x.contiguous(memory_format=torch.channels_last)).float()
        y = labels[i:i + batch].to(device)
        best = logits.topk(5, dim=1).indices
        top1 += best[:, 0].eq(y).sum().item()
        top5 += best.eq(y[:, None]).any(1).sum().item()
    return 100 * top1 / len(pixels), 100 * top5 / len(pixels)


def main():
    names = sys.argv[1:] or ORDER
    assert all(n in ORDER for n in names), f"лимиты: {' '.join(ORDER)}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    pixels, labels, groups = read_test()
    small = load_module("train", "train.py")
    sep = load_module("models", "models.py")

    print(f"Устройство: {torch.cuda.get_device_name() if device.type == 'cuda' else 'процессор'}")
    print(f"Тест CIFAR-100: {len(labels)} картинок, один проход, float32, без TTA\n")
    print(f"{'лимит':>9} {'параметров':>11}  {'top-1, %':>8} {'top-5, %':>8} {'в отчёте':>9}  модель")
    print("-" * 86)
    for name in names:
        ck = torch.load(ROOT / "weights" / f"{name}.pt", map_location="cpu", weights_only=True)
        net = build(ck, groups, small, sep)
        net.load_state_dict(ck["state_dict"], strict=True)
        net = net.to(device, memory_format=torch.channels_last).eval()
        params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert params <= ck["budget"], f"{name}: {params} параметров больше лимита"
        mean = torch.tensor(ck["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(ck["std"], device=device).view(1, 3, 1, 1)
        start = time.time()
        top1, top5 = accuracy(net, pixels, labels, mean, std, device)
        print(f"{ck['budget']:>9,d}".replace(",", " ") + f" {params:>11,d}".replace(",", " ")
              + f"  {top1:8.2f} {top5:8.2f} {ck['recorded_test']:9.2f}  {ck['name']}"
              + f"  ({time.time() - start:.1f} с)", flush=True)


if __name__ == "__main__":
    main()

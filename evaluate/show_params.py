import sys

import torch


def num(n):
    return f"{n:,d}".replace(",", " ")

from run_test import ROOT, ORDER, build, load_module, read_test

name = sys.argv[1] if len(sys.argv) > 1 else "1k"
assert name in ORDER, f"лимиты: {' '.join(ORDER)}"
ck = torch.load(ROOT / "weights" / f"{name}.pt", map_location="cpu", weights_only=True)
_, _, groups = read_test()
net = build(ck, groups, load_module("train", "train.py"), load_module("models", "models.py"))
net.load_state_dict(ck["state_dict"], strict=True)

print(f"{ck['name']}, лимит {num(ck['budget'])}\n")
print("ОБУЧАЕМЫЕ ПАРАМЕТРЫ (входят в лимит)")
total = 0
rows = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
for n, p in rows if len(rows) <= 60 else []:
    total += p.numel()
    print(f"  {n:<45} {'×'.join(map(str, p.shape)):<20} {num(p.numel()):>9}")
if len(rows) > 60:
    print(f"  ({len(rows)} тензоров, построчно не печатаю)")
total = sum(p.numel() for _, p in rows)
print(f"  {'ИТОГО':<45} {'':<20} {num(total):>9}")
print(f"  Лимит {num(ck['budget'])} — {'укладывается' if total <= ck['budget'] else 'ПРЕВЫШЕН'}\n")

buffers = sum(b.numel() for _, b in net.named_buffers())
print(f"БУФЕРЫ (не обучаются, в лимит не входят): {len(list(net.named_buffers()))} шт., {num(buffers)} чисел")
print("  это статистики BatchNorm (running_mean, running_var, num_batches_tracked) и таблица надклассов")
print("\nТа же строка, что в run_test.py:")
print("  sum(p.numel() for p in net.parameters() if p.requires_grad) =", total)

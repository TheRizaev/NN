import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "teachers"))
sys.path.insert(0, str(HERE))
import torch
from runtime import STUDENTS, common, cuda, log, models
from fit import fit
from train import inputs

TEACHER = "dinov2_vitl14"

p = argparse.ArgumentParser()
p.add_argument("--width", type=int, required=True)
p.add_argument("--depth", type=int, required=True)
p.add_argument("--budget", type=int, required=True)
p.add_argument("--epochs", type=int, required=True)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

cuda()
args, meta, mean, std = inputs(TEACHER)
torch.backends.cudnn.benchmark = False
torch.manual_seed(a.seed)
net = models.SepNet(a.width, a.depth).to(device="cuda", memory_format=torch.channels_last)
params = common.count_params(net)
assert 0 < params == sum(q.numel() for q in net.parameters()) <= a.budget, (params, a.budget)
cfg = dict(arch="sep_custom", spec=dict(width=a.width, depth=a.depth), method="kl", params=params, budget=a.budget,
           batch=128, epochs=a.epochs, seed=a.seed, lr=0.05, alpha=0.7, temperature=meta["temperature"], warmup=4,
           opt="sgd", wd=5e-4, mean=mean, std=std, teacher=TEACHER, pretrained_teacher="Meta DINOv2 LVD-142M",
           head_sha256=meta["head_sha256"], cache_count=meta["count"], dataset_sha256=meta["dataset_sha256"])
folder = STUDENTS / f"{TEACHER}_sep{a.width}x{a.depth}_b{a.budget}_kl_a0.7_t4_e{a.epochs}"
log(STUDENTS, f"sep_run: {folder.name}, {params} параметров (лимит {a.budget})")
r = fit(folder, cfg, net, *args)
print(f"ГОТОВО {folder.name}: вал. {r['val_top1']:.2f}% (эп. {r['best_epoch']}), {r['minutes']:.0f} мин", flush=True)

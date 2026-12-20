import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "teachers"))
sys.path.insert(0, str(HERE))
import torch
from torch import nn
from torch.nn import functional as F
from runtime import STUDENTS, common, cuda, log, save
from fit import fit
from train import build, inputs

TEACHER, ARCH, EPOCHS, SEED, BATCH = "dinov2_vitl14", "wrn38", 25, 42, 128


class Upsampled(nn.Module):
    def __init__(self, net, scale):
        super().__init__()
        self.net, self.scale = net, scale

    def forward(self, x):
        if self.scale != 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
            x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x)


def run(scale, loaded):
    args, meta, mean, std = loaded
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(SEED)
    net = Upsampled(build(ARCH), scale).cuda()
    params = common.count_params(net)
    assert params == sum(p.numel() for p in net.parameters()) <= 1_000_000, params
    cfg = dict(arch=ARCH, method="kl", params=params, budget=1000000, batch=BATCH, epochs=EPOCHS, seed=SEED,
               lr=0.1, alpha=0.7, temperature=meta["temperature"], warmup=4, opt="sgd", wd=5e-4, mean=mean,
               std=std, teacher=TEACHER, head_sha256=meta["head_sha256"], cache_count=meta["count"],
               dataset_sha256=meta["dataset_sha256"], internal_upsample=scale, input="32x32 RGB")
    folder = STUDENTS / f"res_{ARCH}_up{scale}_e{EPOCHS}"
    log(STUDENTS, f"res_test: {folder.name}, {params} параметров, увеличение x{scale}")
    return fit(folder, cfg, net, *args)


def main():
    cuda()
    loaded = inputs(TEACHER)
    results = {}
    for scale in (1, 2):
        try:
            r = run(scale, loaded)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log(STUDENTS, f"res_test: x{scale} не помещается в память при batch {BATCH}")
            r = None
        results[scale] = r
        if r:
            print(f"x{scale}: вал. {r['val_top1']:.2f}% (эп. {r['best_epoch']}), {r['minutes']:.0f} мин", flush=True)
    if results.get(1) and results.get(2):
        delta = results[2]["val_top1"] - results[1]["val_top1"]
        verdict = ("увеличение помогает" if delta >= 2 else
                   "слабый эффект" if delta >= 0.7 else "эффекта нет (в пределах шума)")
        print(f"\nРАЗРЕШЕНИЕ: 32→64 даёт {delta:+.2f} п.п. на валидации за {EPOCHS} эпох — {verdict}", flush=True)
        save(STUDENTS / "res_test.json", dict(up1=results[1], up2=results[2], delta_pp=round(delta, 2),
                                              verdict=verdict))


if __name__ == "__main__":
    main()

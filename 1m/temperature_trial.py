import json
import os
import subprocess
import sys
import time
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "teachers"))
from runtime import common, cuda, lock, log, save, torch

SUNDAY = P / "sunday_2026_12_13"
OUT = SUNDAY / "sep96_depth5_T2_a0.7"
REFERENCE = P / "comparison" / "sep_deep"
PLAN = OUT / "queued.json"
REQUIRED = (P/"comparison"/"wrn38", SUNDAY/"p500k"/"sep131_T4_a0.7")
CANCELLED = REQUIRED[1]/"cancelled.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ready():
    return all((p/"stage_200.json").exists() and read(p/"stage_200.json")["epochs_done"] == 200
               for p in (REQUIRED[:1] if CANCELLED.exists() else REQUIRED))


def train():
    from gpu_bench import cap
    from train import build, inputs
    from fit import fit

    if not ready():
        raise RuntimeError("WRN 1M and SepNet 500K must both complete epoch 200")
    cfg = dict(read(REFERENCE/"config.json"), temperature=2)
    if cfg != read(PLAN)["config"]:
        raise ValueError("Reference configuration changed")
    cuda()
    cap(read(P/"hardware"/"student_capacity.json")["per_worker_gib"]["sep_deep"])
    data, meta, mean, std = inputs(cfg["teacher"])
    assert (meta["head_sha256"], meta["dataset_sha256"], meta["count"], mean, std) == (
        cfg["head_sha256"], cfg["dataset_sha256"], cfg["cache_count"], cfg["mean"], cfg["std"])
    torch.manual_seed(cfg["seed"])
    net = build(cfg["arch"])
    torch.cuda.manual_seed(cfg["seed"])
    assert common.count_params(net) == cfg["params"] == 957316
    log(OUT, f"PID {os.getpid()} on {torch.cuda.get_device_name()}, device={next(net.parameters()).device}, T=2 alpha=0.7, parameters=957316, resume={(OUT/'last.pt').exists()}")
    fit(OUT, cfg, net, *data, stop_epoch=200, extra_metrics=True)


def after_required():
    if not PLAN.exists() or not ready():
        return
    with lock(OUT/"dispatch"):
        for attempt in range(2):
            if (OUT/"result.json").exists():
                break
            with (OUT/"worker.log").open("a", encoding="utf-8") as stream:
                proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                                        stdout=stream, stderr=subprocess.STDOUT)
                save(SUNDAY/"active.json", dict(job=OUT.name, pid=proc.pid, manager_pid=os.getpid(), start=time.time()))
                log(SUNDAY, f"Starting {OUT.name}, PID {proc.pid}, attempt {attempt+1}")
                code = proc.wait()
            if code:
                log(SUNDAY, f"{OUT.name} exited {code}; see {OUT}/worker.log")
        if not (OUT/"result.json").exists():
            raise RuntimeError("T=2 comparison failed; retained its checkpoint and logs")
        result = read(OUT/"result.json")
        reference = read(REFERENCE/"result.json")
        save(OUT/"comparison.json", dict(t2_best_top1=result["val_top1"], t4_best_top1=reference["val_top1"],
                                         delta_pp=result["val_top1"]-reference["val_top1"]))


if __name__ == "__main__":
    train()

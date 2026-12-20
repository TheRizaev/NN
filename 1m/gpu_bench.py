import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "teachers"))
from runtime import CACHE, common, cuda, lock, models, save, torch
from torch.nn import functional as F


def telemetry():
    fields = "utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw,power.limit"
    cmd = ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    line = subprocess.check_output(cmd, text=True, creationflags=subprocess.CREATE_NO_WINDOW).splitlines()[0]
    return dict(zip(fields.split(","), map(float, line.split(","))))


def cap(gib=None):
    torch.cuda.init()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    free = min(free, telemetry()["memory.free"] * 2**20)
    available = free - 1536 * 2**20
    if gib is not None:
        available = min(available, gib * 2**30)
    if available < 256 * 2**20:
        raise RuntimeError("Insufficient VRAM with 1 GiB reserve")
    torch.cuda.set_per_process_memory_fraction(available / total)


def stamps():
    folder = CACHE / "dinov2_vitl14"
    return sorted(p.stat().st_mtime for p in folder.glob("view??_*.pt") if not p.name.startswith("view00_"))


def cache_rate(times):
    return 3000 * (len(times)-1) / (times[-1]-times[0]) if len(times)>1 else None


def work(seconds, batch=32, arch="wrn38", start_at=0, real=False, barrier=None, output=None):
    from train import build, inputs
    torch.manual_seed(42)
    model = build(arch)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    x = torch.randn((batch, 3, 32, 32), device="cuda").contiguous(memory_format=torch.channels_last)
    labels = torch.randint(100, (batch,), device="cuda")
    target = (torch.randn(batch, 100, device="cuda")/4).softmax(1)
    if real:
        (all_labels, train, _, train_batch, _), *_ = inputs("dinov2_vitl14")
    def step():
        optimizer.zero_grad(set_to_none=True)
        if real:
            ids = train[torch.randint(len(train), (batch,), device="cuda")]
            pixels, logits = train_batch(ids)
            truths, probs = all_labels[ids], (logits.float()/4).softmax(1)
        else:
            pixels, truths, probs = x, labels, target
        with torch.autocast("cuda"):
            predictions = model(pixels).float()
        loss = .3*F.cross_entropy(predictions, truths)+.7*16*F.kl_div((predictions/4).log_softmax(1), probs, reduction="batchmean")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    if barrier:
        output.with_suffix(".ready").touch()
        timeout = time.monotonic()+180
        while not barrier.exists():
            if barrier.with_suffix(".abort").exists() or time.monotonic()>timeout:
                raise RuntimeError("Benchmark group cancelled")
            time.sleep(.1)
    if start_at and time.time() > start_at:
        raise RuntimeError("Training benchmark missed synchronized start")
    while time.time() < start_at:
        time.sleep(.05)
    start = time.time()
    count = 0
    samples = []
    last = 0
    while time.time()-start < seconds:
        if time.time()-last >= 4:
            sample = telemetry()
            if sample["memory.free"] < 1152:
                raise RuntimeError("VRAM reserve reached")
            samples.append(sample)
            last = time.time()
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        count += 4*batch
    return dict(start=start, end=time.time(), batch=batch, images=count, ips=count/(time.time()-start),
                samples=samples, allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def overlap():
    folder = P / "hardware"
    with lock(folder):
        out = folder / "cache_overlap.json"
        if out.exists():
            return
        baseline = stamps()[-7:]
        samples = []
        for _ in range(5):
            samples.append(telemetry())
            time.sleep(1)
        cap(1.5)
        mixed = work(130)
        times = [t for t in stamps() if mixed["start"] <= t <= mixed["end"]]
        save(out, dict(baseline=cache_rate(baseline), baseline_intervals=len(baseline)-1,
                       solo_samples=samples, overlap=cache_rate(times), overlap_intervals=len(times)-1,
                       student=mixed, cache_stamps=times, no_experiment_weights=True))
        print(out.read_text(), flush=True)


if __name__ == "__main__":
    cuda()
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--arch", default="wrn38")
    p.add_argument("--gib", type=float)
    p.add_argument("--seconds", type=int, default=18)
    p.add_argument("--start-at", type=float, default=0)
    p.add_argument("--real", action="store_true")
    p.add_argument("--barrier", type=Path)
    args = p.parse_args()
    if args.output:
        cap(args.gib)
        save(args.output, work(args.seconds, args.batch, args.arch, args.start_at, args.real, args.barrier, args.output))
    else:
        overlap()

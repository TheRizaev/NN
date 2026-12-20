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
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "cifar-100-python"
OUTPUT = ROOT / "results"

MODEL = "SepNet(91,3)"
BUDGET, EXPECTED = 500000, 499872
BATCH, EPOCHS, LR, WARMUP, AMP = 128, 200, 0.05, 1, True
WARM_NAME = "p500k_sep_ens_warm67"
COLD_NAME = "p500k_sep_ens_fresh"
MIN_FREE_MIB = 4300
RECIPE = dict(optimizer="SGD", momentum=0.9, nesterov=True, wd=0.0005,
              aug="strong", mixup_alpha=0.4, teacher="ensemble8", temperature=2., kd_share=0.9)

TEACHERS = [("p1m_mixup/seed42", 38), ("p1m_cutmix/seed42", 38), ("p1m_e200/seed42", 38),
            ("p1m_e100/seed42", 38), ("p500k_kd/seed42", 26), ("p500k_e400/seed42", 26),
            ("final_p500k_mixup/seed42", 26), ("final_p500k_mixup/seed43", 26)]


def read(name):
    with (DATA / name).open("rb") as f:
        data = pickle.load(f, encoding="bytes")
    return data[b"data"].reshape(-1, 3, 32, 32), np.array(data[b"fine_labels"]), np.array(data[b"coarse_labels"])


def load_data(device):
    pixels, labels, _ = read("train")
    rng = np.random.default_rng(42)
    train, val = [], []
    for label in range(100):
        ids = rng.permutation(np.flatnonzero(labels == label))
        val.extend(ids[:50])
        train.extend(ids[50:])
    images = torch.from_numpy(pixels).to(device=device, dtype=torch.float32).div_(255)
    train = torch.as_tensor(np.asarray(train), device=device)
    std, mean = torch.std_mean(images[train], dim=(0, 2, 3), unbiased=False)
    images.sub_(mean.view(1, 3, 1, 1)).div_(std.view(1, 3, 1, 1))
    return dict(images=images.contiguous(memory_format=torch.channels_last),
                labels=torch.as_tensor(labels, dtype=torch.long, device=device),
                train=train, val=torch.as_tensor(np.asarray(val), device=device),
                mean=mean.tolist(), std=std.tolist())


def augment(x):
    n, c = x.shape[:2]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    top, left = torch.randint(9, (2, n, 1), device=x.device)
    steps = torch.arange(32, device=x.device)
    x = padded[torch.arange(n, device=x.device)[:, None, None, None],
               torch.arange(c, device=x.device)[None, :, None, None],
               (top + steps)[:, None, :, None], (left + steps)[:, None, None, :]]
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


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
    def __init__(self, width, blocks):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        inputs = width
        for stage, outputs in enumerate((width, 2 * width, 4 * width)):
            for b in range(blocks):
                layers.append(SepBlock(inputs, outputs, 2 if stage and not b else 1))
                inputs = outputs
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(inputs, 100)]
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
    def __init__(self, width, blocks):
        super().__init__()
        layers = [nn.Conv2d(3, 16, 3, padding=1, bias=False)]
        inputs = 16
        for stage, outputs in enumerate((width, 2 * width, 4 * width)):
            for b in range(blocks):
                layers.append(WideBlock(inputs, outputs, 2 if stage and not b else 1))
                inputs = outputs
        layers += [nn.BatchNorm2d(inputs), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                   nn.Linear(inputs, 100)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * progress))


def build():
    return SepNet(91, 3)


def prepare_teachers(config):
    teachers = []
    config["teacher_sha256"] = {}
    for path, width in TEACHERS:
        file = OUTPUT / path / "best.pt"
        config["teacher_sha256"][path] = hashlib.sha256(file.read_bytes()).hexdigest()
        state = torch.load(file, map_location="cpu", weights_only=True)
        teacher = WRN(width, 2).to("cuda", memory_format=torch.channels_last)
        teacher.load_state_dict(state["state_dict"])
        teachers.append(teacher.eval().requires_grad_(False))
    return teachers


def load_origin(model, seed, data, say):
    path = OUTPUT / "p500k_sep_ens_interrupted/seed42/best.pt"
    source = torch.load(path, map_location="cpu", weights_only=True)
    if (source["epoch"], source["seed"], seed, source["params"]) != (67, 42, 42, EXPECTED):
        raise ValueError("invalid warm-start checkpoint")
    model.load_state_dict(source["state_dict"])
    score, _ = validate(model, data)
    if abs(score - source["val_single"]) > 0.1:
        raise ValueError(f"source validation mismatch: {score}")
    origin = dict(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  epoch=67, recorded_val=source["val_single"], reloaded_val=score,
                  reset=["optimizer", "scaler", "rng"], schedule="original cosine, next step 67*352")
    say("warm-start " + json.dumps(origin))
    return 67, origin


def make_optimizer(model):
    groups = [dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=0.0005),
              dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)]
    return torch.optim.SGD(groups, lr=LR, momentum=0.9, nesterov=True)


def training_loss(model, teachers, x, y):
    x = augment(x)
    other = torch.randperm(len(x), device=x.device)
    share = torch.distributions.Beta(0.4, 0.4).sample().item()
    x = share * x + (1 - share) * x[other]
    with torch.autocast("cuda", dtype=torch.float16):
        with torch.no_grad():
            target = sum((net(x).float() / 2).softmax(1) for net in teachers) / len(teachers)
        logits = model(x)
        ce = share * F.cross_entropy(logits, y) + (1-share) * F.cross_entropy(logits, y[other])
    kd = F.kl_div((logits.float()/2).log_softmax(1), target, reduction="batchmean")
    return 0.9 * 4 * kd + 0.1 * ce


@contextlib.contextmanager
def exclusive_gpu():
    path = ROOT.parent / "queue_logs" / "cuda0.worker.lock"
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


@torch.inference_mode()
def validate(model, data):
    model.eval()
    counts = torch.zeros(2, device="cuda", dtype=torch.long)
    for ids in data["val"].split(128):
        with torch.autocast("cuda", enabled=AMP):
            scores = model(data["images"][ids])
        if not scores.isfinite().all():
            raise FloatingPointError("nonfinite validation logits")
        correct = scores.topk(5).indices.eq(data["labels"][ids, None])
        counts[0] += scores.argmax(1).eq(data["labels"][ids]).sum()
        counts[1] += correct.any(1).sum()
    return [round(100 * n / len(data["val"]), 2) for n in counts.tolist()]


def train(seed, warm):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    name = WARM_NAME if warm else COLD_NAME
    folder = OUTPUT / name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").is_file():
        return
    last = folder / "last.pt"
    if not last.exists() and any((folder / f).exists() for f in ("best.pt", "history.csv")):
        raise RuntimeError("incomplete run without last.pt: inspect original files")

    def say(message):
        print(message, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as log:
            print(message, file=log)

    free, total_vram = torch.cuda.mem_get_info()
    if free < MIN_FREE_MIB * 1024**2:
        raise SystemExit(75)
    torch.cuda.set_per_process_memory_fraction(min(0.82, (free - 512 * 1024**2) / total_vram))
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = load_data(torch.device("cuda:0"))
    if (len(data["train"]), len(data["val"])) != (45000, 5000):
        raise ValueError("unexpected split")
    model = build().to("cuda", memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params != EXPECTED or params > BUDGET:
        raise ValueError(f"invalid parameter count {params}")
    config = dict(recipe=RECIPE, seed=seed, split_seed=42, model=MODEL, budget=BUDGET,
                  epochs=EPOCHS, batch=BATCH, lr=LR, warmup=WARMUP, amp=AMP, mode=name)
    teachers = prepare_teachers(config)
    opt = make_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    steps = math.ceil(len(data["train"]) / BATCH)
    total = steps * EPOCHS
    history = []
    epoch = 0
    best_val = -1.
    best_epoch = 0
    origin = None
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=True)
        if s["config"] != config:
            raise ValueError("checkpoint configuration mismatch")
        model.load_state_dict(s["state_dict"])
        opt.load_state_dict(s["optimizer"])
        scaler.load_state_dict(s["scaler"])
        epoch, history, origin = s["epoch"], s["history"], s["origin"]
        best_val, best_epoch = s["best_val"], s["best_epoch"]
        if s["scheduler"] != dict(next_step=epoch * steps, total_steps=total, warmup_steps=WARMUP * steps):
            raise ValueError("checkpoint schedule mismatch")
        if epoch == best_epoch:
            atomic(folder / "best.pt", lambda out: torch.save(s, out))
        save_history(folder, history)
        restore_rng(s["rng"])
        del s
    elif warm:
        epoch, origin = load_origin(model, seed, data, say)
        best_val, _ = validate(model, data)
        best_epoch = epoch

    def checkpoint(completed, val):
        snapshot = dict(state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=dict(next_step=completed * steps, total_steps=total, warmup_steps=WARMUP * steps),
                        scaler=scaler.state_dict(), rng=rng_state(), epoch=completed, params=params,
                        seed=seed, val_single=val, best_val=best_val, best_epoch=best_epoch,
                        config=config, origin=origin, history=history, mean=data["mean"], std=data["std"])
        atomic(last, lambda out: torch.save(snapshot, out))
        if best_epoch == completed:
            atomic(folder / "best.pt", lambda out: torch.save(snapshot, out))
        save_history(folder, history)

    if warm and not last.exists():
        checkpoint(epoch, best_val)
    say(f"{name} seed={seed} {MODEL} params={params}/{BUDGET} device={next(model.parameters()).device} "
        f"GPU={torch.cuda.get_device_name()} epoch={epoch+1}/{EPOCHS} "
        f"next_lr={LR * lr_factor(epoch * steps, total, WARMUP * steps):.8f}")
    first_epoch = epoch + 1
    for epoch in range(first_epoch, EPOCHS + 1):
        tick = time.monotonic()
        model.train()
        order = data["train"][torch.randperm(len(data["train"]), device="cuda")]
        loss_sum = torch.zeros((), device="cuda")
        probe = next(model.parameters())
        before = probe.detach().clone()
        updated = False
        for i, ids in enumerate(order.split(BATCH)):
            step = (epoch - 1) * steps + i
            rate = LR * lr_factor(step, total, WARMUP * steps)
            for group in opt.param_groups:
                group["lr"] = rate
            x, y = data["images"][ids], data["labels"][ids]
            loss = training_loss(model, teachers, x, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"nonfinite loss at epoch={epoch} step={i+1}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach()
            if i in (0, 9, 49, steps - 1) and not updated:
                delta = (probe.detach() - before).abs().max().item()
                if not math.isfinite(delta):
                    raise FloatingPointError("nonfinite parameter update")
                updated = delta > 0
                if updated and epoch == first_epoch:
                    say(f"CUDA update step={i+1} loss={loss.item():.6f} max_abs_delta={delta:.8g}")
            if epoch == first_epoch and (i + 1) % 64 == 0:
                say(f"epoch {epoch} batch {i+1}/{steps} loss={loss.item():.4f} "
                    f"elapsed={time.monotonic()-tick:.1f}s")
        if not updated:
            raise RuntimeError("no weight update during epoch")
        val, top5 = validate(model, data)
        seconds = time.monotonic() - tick
        row = dict(epoch=epoch, train_loss=round(loss_sum.item()/steps, 5), val_single=val,
                   val_top5=top5, lr_last=rate, seconds=round(seconds, 2))
        history.append(row)
        if val > best_val:
            best_val, best_epoch = val, epoch
        checkpoint(epoch, val)
        eta = np.median([r["seconds"] for r in history[-5:]]) * (EPOCHS-epoch) / 3600
        say(f"epoch {epoch}/{EPOCHS} loss={row['train_loss']} val={val:.2f}% top5={top5:.2f}% "
            f"best={best_val:.2f}% seconds={seconds:.1f} ETA={eta:.2f}h")
    saved = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state_dict"])
    check, top5 = validate(model, data)
    if abs(check - best_val) > 0.1:
        raise RuntimeError(f"best checkpoint validation mismatch: {check}, {best_val}")
    result = dict(name=name, config=config, seed=seed, budget=BUDGET, params=params,
                  best_epoch=best_epoch, val_single=best_val, val_reloaded=check,
                  val_top5_reloaded=top5, test_single=None, origin=origin)
    atomic(folder / "result.json", lambda out: out.write(json.dumps(result, indent=2).encode()))
    say(f"DONE validation {best_val}% epoch {best_epoch}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warm67", action="store_true")
    args = parser.parse_args()
    with exclusive_gpu():
        train(args.seed, args.warm67)

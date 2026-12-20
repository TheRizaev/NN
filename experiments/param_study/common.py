import csv
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "cifar-100-python"


def _read(name):
    with (DATA / name).open("rb") as f:
        data = pickle.load(f, encoding="bytes")
    images = data[b"data"].reshape(-1, 3, 32, 32)
    return images, np.array(data[b"fine_labels"]), np.array(data[b"coarse_labels"])


def split_indices(labels, seed=42):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in range(100):
        ids = rng.permutation(np.flatnonzero(labels == label))
        val.extend(ids[:50])
        train.extend(ids[50:])
    return np.asarray(train), np.asarray(val)


def superclasses():
    _, fine, coarse = _read("train")
    pairs = sorted(set(zip(fine.tolist(), coarse.tolist())))
    assert [f for f, _ in pairs] == list(range(100))
    return torch.tensor([c for _, c in pairs])


def load_data(device):
    pixels, labels, _ = _read("train")
    test_pixels, test_labels, _ = _read("test")
    train, val = split_indices(labels)
    to_tensor = lambda p: torch.from_numpy(p).to(device=device, dtype=torch.float32).div_(255)
    images, test_images = to_tensor(pixels), to_tensor(test_pixels)
    train_t = torch.as_tensor(train, device=device)
    std, mean = torch.std_mean(images[train_t], dim=(0, 2, 3), unbiased=False)
    for x in (images, test_images):
        x.sub_(mean.view(1, 3, 1, 1)).div_(std.view(1, 3, 1, 1))
    as_long = lambda y: torch.as_tensor(y, dtype=torch.long, device=device)
    return dict(images=images.contiguous(memory_format=torch.channels_last),
                labels=as_long(labels), train=train_t,
                val=torch.as_tensor(val, device=device),
                test_images=test_images.contiguous(memory_format=torch.channels_last),
                test_labels=as_long(test_labels), mean=mean.tolist(), std=std.tolist())


def weak_augment(x):
    x = F.pad(x, (2, 2, 2, 2), mode="reflect")
    top, left = torch.randint(5, (2,)).tolist()
    x = x[:, :, top:top + 32, left:left + 32]
    return x.flip(3) if torch.rand(()).item() < 0.5 else x


def strong_augment(x):
    n, c = x.shape[:2]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    top, left = torch.randint(9, (2, n, 1), device=x.device)
    steps = torch.arange(32, device=x.device)
    x = padded[torch.arange(n, device=x.device)[:, None, None, None],
               torch.arange(c, device=x.device)[None, :, None, None],
               (top + steps)[:, None, :, None], (left + steps)[:, None, None, :]]
    flip = torch.rand(n, 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


AUGMENT = dict(weak=weak_augment, strong=strong_augment, none=lambda x: x)


def mix(x, kind):
    other = torch.randperm(len(x), device=x.device)
    if kind == "mixup":
        share = torch.distributions.Beta(0.4, 0.4).sample().item()
        return share * x + (1 - share) * x[other], other, share
    if kind == "cutmix" and torch.rand(()).item() < 0.5:
        share = torch.distributions.Beta(1.0, 1.0).sample().item()
        side = math.sqrt(1 - share)
        h, w = int(32 * side), int(32 * side)
        top, left = torch.randint(32 - h + 1, ()).item(), torch.randint(32 - w + 1, ()).item()
        x = x.clone()
        x[:, :, top:top + h, left:left + w] = x[other][:, :, top:top + h, left:left + w]
        return x, other, 1 - h * w / (32 * 32)
    return x, other, 1.0


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.inference_mode()
def evaluate(model, images, labels, ids=None, amp=False):
    model.eval()
    ids = torch.arange(len(labels), device=labels.device) if ids is None else ids
    correct = torch.zeros(2, dtype=torch.long, device=labels.device)
    for part in ids.split(500):
        x, y = images[part], labels[part]
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            first = model(x).float()
            both = first + model(x.flip(3)).float()
        correct[0] += (first.argmax(1) == y).sum()
        correct[1] += (both.argmax(1) == y).sum()
    return [round(100 * n / len(ids), 2) for n in correct.tolist()]


def make_optimizer(model, cfg):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    groups = [dict(params=decay, weight_decay=cfg["wd"]), dict(params=no_decay, weight_decay=0)]
    if cfg["opt"] == "sgd":
        return torch.optim.SGD(groups, lr=cfg["lr"], momentum=0.9, nesterov=True)
    return torch.optim.AdamW(groups, lr=cfg["lr"])


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * progress))


TEACHERS = {
    "p1m": [("experiments/big/results/p1m_mixup/seed42", 38)],
    "ensemble8": [("experiments/big/results/p1m_mixup/seed42", 38),
                  ("experiments/big/results/p1m_cutmix/seed42", 38),
                  ("experiments/big/results/p1m_e200/seed42", 38),
                  ("experiments/big/results/p1m_e100/seed42", 38),
                  ("experiments/big/results/p500k_kd/seed42", 26),
                  ("experiments/big/results/p500k_e400/seed42", 26),
                  ("experiments/big/results/final_p500k_mixup/seed42", 26),
                  ("experiments/big/results/final_p500k_mixup/seed43", 26)],
}


def load_teachers(name, data, amp=False):
    import models
    device = data["labels"].device
    teachers = []
    for folder, width in TEACHERS[name]:
        saved = torch.load(ROOT.parent / folder / "best.pt", map_location=device, weights_only=True)
        teacher = models.WRN(width, 2).to(device, memory_format=torch.channels_last)
        teacher.load_state_dict(saved["state_dict"])
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
        check = evaluate(teacher, data["images"], data["labels"], data["val"], amp)[0]
        assert abs(check - saved["val_single"]) < 0.1, (folder, check, saved["val_single"])
        teachers.append(teacher)
    return teachers


def run(name, model, cfg, seed, data, loss=None):
    folder = ROOT / name / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    params = count_params(model)
    assert params <= cfg["budget"], f"{params} > {cfg['budget']}"
    device = data["labels"].device
    augment = AUGMENT[cfg["aug"]]
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler(enabled=cfg.get("amp", False))
    steps_per_epoch = math.ceil(len(data["train"]) / cfg["batch"])
    cycles = cfg.get("cycles", 1)
    cycle_steps = cfg["epochs"] * steps_per_epoch // cycles
    warmup = cfg.get("warmup", 0) * steps_per_epoch
    smoothing = cfg.get("label_smoothing", 0.0)
    mixing = cfg.get("mix")
    teachers = load_teachers(cfg["teacher"], data, cfg.get("amp", False)) if cfg.get("teacher") else None
    temperature, kd_share = cfg.get("kd_temperature", 1.0), cfg.get("kd_share", 0.0)
    log = (folder / "log.txt").open("w", encoding="utf-8")
    say = lambda text: (print(text, flush=True), log.write(text + "\n"), log.flush())
    say(f"{name} seed {seed}: {params} parameters (limit {cfg['budget']}), config {json.dumps(cfg)}")
    best, history, step, start = -1.0, [], 0, time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        order = data["train"][torch.randperm(len(data["train"]), device=device)]
        total = torch.zeros((), device=device)
        for ids in order.split(cfg["batch"]):
            factor = lr_factor(step % cycle_steps, cycle_steps, warmup if step < cycle_steps else 0)
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * factor
            x = augment(data["images"][ids])
            y = data["labels"][ids]
            if mixing:
                x, other, share = mix(x, mixing)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.get("amp", False)):
                logits = model(x)
                if mixing:
                    value = (share * F.cross_entropy(logits, y)
                             + (1 - share) * F.cross_entropy(logits, y[other]))
                else:
                    value = (loss(logits, y, x) if loss else
                             F.cross_entropy(logits, y, label_smoothing=smoothing))
                if teachers:
                    with torch.no_grad():
                        target = sum((teacher(x).float() / temperature).softmax(1) for teacher in teachers)
                        target = target / len(teachers)
            if teachers:
                soft = F.kl_div((logits.float() / temperature).log_softmax(1), target,
                                reduction="batchmean")
                value = kd_share * temperature ** 2 * soft + (1 - kd_share) * value.float()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(value).backward()
            scaler.step(optimizer)
            scaler.update()
            total += value.detach()
            step += 1
        val_single, val_flip = evaluate(model, data["images"], data["labels"], data["val"],
                                        cfg.get("amp", False))
        row = dict(epoch=epoch, train_loss=round(total.item() / steps_per_epoch, 4),
                   val_single=val_single, val_flip=val_flip,
                   minutes=round((time.time() - start) / 60, 2))
        history.append(row)
        if val_single > best:
            best = val_single
            torch.save(dict(state_dict=model.state_dict(), params=params, epoch=epoch,
                            val_single=val_single, val_flip=val_flip, seed=seed, config=cfg,
                            mean=data["mean"], std=data["std"]), folder / "best.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg["epochs"]:
            say(f"epoch {epoch:3d}  loss {row['train_loss']:.3f}  val {val_single:.2f}% "
                f"(flip {val_flip:.2f}%)  best {best:.2f}%  {row['minutes']:.1f} min")
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    saved = torch.load(folder / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    check = evaluate(model, data["images"], data["labels"], data["val"], cfg.get("amp", False))
    assert check == [saved["val_single"], saved["val_flip"]], (check, saved["val_single"])
    test_single = test_flip = None
    if cfg.get("final", True):
        test_single, test_flip = evaluate(model, data["test_images"], data["test_labels"],
                                          amp=cfg.get("amp", False))
    result = dict(name=name, budget=cfg["budget"], params=params, seed=seed,
                  best_epoch=saved["epoch"], val_single=saved["val_single"],
                  val_flip=saved["val_flip"], test_single=test_single, test_flip=test_flip,
                  minutes=round((time.time() - start) / 60, 1), config=cfg)
    (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    say(f"DONE {name} seed {seed}: {params} params, best epoch {saved['epoch']}, "
        f"val {saved['val_single']:.2f}% (flip {saved['val_flip']:.2f}%), "
        f"TEST {test_single}% (flip {test_flip}%)")
    log.close()
    return result


def main(name, build, cfg, default_seeds=(42,)):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(default_seeds))
    parser.add_argument("--epochs", type=int, default=cfg["epochs"])
    parser.add_argument("--count", action="store_true", help="только посчитать параметры")
    args = parser.parse_args()
    cfg = dict(cfg, epochs=args.epochs)
    if args.count:
        model = build()
        print(f"{name}: {count_params(model)} parameters (limit {cfg['budget']})")
        return
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    data = load_data(device)
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = build().to(device, memory_format=torch.channels_last)
        run(name, model, cfg, seed, data)


def result_directory(name):
    if name == "p1k":
        return ROOT / name / "axial"
    if name in ("p50k", "p100k", "p500k"):
        return ROOT / name / "sep_transfer"
    return ROOT / name

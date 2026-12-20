import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teachers"))
from fit import fit
from dense import densenet
from runtime import CACHE, STUDENTS, class_names, common, cuda, data, digest, lock, log, models, save, torch, views


def build(arch):
    from families import make
    report = STUDENTS / "hardware" / "architectures.json"
    if report.exists():
        spec = json.loads(report.read_text())["chosen"][arch]["spec"]
    else:
        spec = {"sep131": {"width": 131, "depth": 3}, "wrn38": {}, "dense24": {"growth": 24, "depth": 7}}[arch]
    model = make(arch, spec).to(device="cuda", memory_format=torch.channels_last)
    assert 0 < common.count_params(model) == sum(p.numel() for p in model.parameters()) <= 1_000_000
    return model


def inputs(name):
    folder = CACHE / name
    meta = json.loads((folder / "manifest.json").read_text())
    pixels, labels, train, val = data()
    if digest(common.DATA / "train") != meta["dataset_sha256"] or class_names() != meta["classes"]:
        raise ValueError("CIFAR dataset/class order mismatch")
    if not torch.equal(train, torch.load(folder / "train_ids.pt", weights_only=True)):
        raise ValueError("Wrong split")
    count = meta["count"]
    coords = torch.empty((count, len(train), 3), dtype=torch.uint8, device="cuda")
    targets = torch.empty((count, len(train), 100), dtype=torch.float16, device="cuda")
    for v in range(count):
        for i in range(0, len(train), meta["shard_size"]):
            item = torch.load(folder / f"view{v:02d}_{i:05d}.pt", weights_only=True)
            part = slice(i, min(i+meta["shard_size"], len(train)))
            if not torch.equal(train[part], item["ids"]) or not item["logits"].isfinite().all():
                raise ValueError(f"Invalid cache at view {v}, row {i}")
            coords[v, part], targets[v, part] = item["coords"], item["logits"]
    train, val, pixels, labels = [t.cuda() for t in (train, val, pixels, labels)]
    pos = torch.full((len(labels),), -1, device="cuda", dtype=torch.long)
    pos[train] = torch.arange(len(train), device="cuda")
    sums = torch.zeros(3, device="cuda", dtype=torch.float64)
    squares = torch.zeros_like(sums)
    for ids in train.split(500):
        batch = pixels[ids].float().div_(255)
        sums += batch.sum(dim=(0, 2, 3), dtype=torch.float64)
        squares += batch.square().sum(dim=(0, 2, 3), dtype=torch.float64)
    mean = sums / (len(train)*1024)
    std = (squares / (len(train)*1024) - mean.square()).sqrt()
    mean, std = [t.float().view(1, 3, 1, 1) for t in (mean, std)]

    def normalize(x):
        return x.float().div_(255).sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)

    def train_batch(ids):
        row = pos[ids]
        v = torch.randint(count, (len(ids),), device="cuda")
        return normalize(views(pixels[ids], coords[v, row])), targets[v, row]

    return (labels, train, val, train_batch, lambda ids: normalize(pixels[ids])), meta, mean.flatten().tolist(), std.flatten().tolist()


def trial(name, arch, alpha, temp, epochs, loaded, method="kl", seed=42):
    args, meta, mean, std = loaded
    torch.backends.cudnn.benchmark = False
    key = f"{name}_{arch}_{method}_a{alpha}_t{temp}_e{epochs}"
    if seed != 42:
        key += f"_seed{seed}"
    existing = STUDENTS / key / "config.json"
    if existing.exists():
        batch = json.loads(existing.read_text())["batch"]
    else:
        batch = measure_student_batch(arch, args)
    torch.manual_seed(seed)
    net = build(arch)
    cfg = dict(arch=arch, method=method, params=common.count_params(net), budget=1000000, batch=batch, epochs=epochs,
               seed=seed, lr=0.1 if arch == "wrn38" else 0.05, alpha=alpha, temperature=temp,
               warmup=4, opt="sgd", wd=5e-4, mean=mean, std=std, teacher=name,
               pretrained_teacher="Meta DINOv2 LVD-142M", head_sha256=meta["head_sha256"],
               cache_count=meta["count"], dataset_sha256=meta["dataset_sha256"])
    result = fit(STUDENTS / key, cfg, net, *args)
    return dict(key=key, **result)


def measure_student_batch(arch, args):
    labels, train, _, train_batch, _ = args
    def check(size):
        net = build(arch)
        ids = train[:size]
        x, _ = train_batch(ids)
        with torch.autocast("cuda"):
            output = net(x)
        torch.nn.functional.cross_entropy(output.float(), labels[ids]).backward()
        torch.cuda.synchronize()
        return torch.cuda.mem_get_info()[0] > 1536 * 2**20
    for size in (128, 96, 64, 32, 16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            if check(size):
                log(STUDENTS, f"{arch} batch {size}, backward peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
                return size
        except torch.cuda.OutOfMemoryError:
            log(STUDENTS, f"{arch} batch {size} OOM, reducing")
    raise RuntimeError(f"Insufficient CUDA memory for {arch}")


@torch.inference_mode()
def finalize(chosen, loaded):
    path = STUDENTS / chosen["key"] / "best.pt"
    cfg = chosen["config"]
    net = build(cfg["arch"]).eval()
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net.load_state_dict(ck["state_dict"], strict=True)
    labels, _, val, _, val_fn = loaded[0]
    hits = 0
    with torch.autocast("cuda"):
        for ids in val.split(cfg["batch"]):
            hits += (net(val_fn(ids)).argmax(1) == labels[ids]).sum().item()
    assert abs(100*hits/len(val) - chosen["val_top1"]) <= 0.10
    selection = dict(key=chosen["key"], sha256=digest(path), val_top1=chosen["val_top1"])
    decision_path = STUDENTS / "selection.json"
    if decision_path.exists() and json.loads(decision_path.read_text()) != selection:
        raise ValueError("Final selection already locked")
    save(decision_path, selection)
    result_file = STUDENTS / "final.json"
    if not result_file.exists():
        pix, target, _ = common._read("test")
        labels = torch.from_numpy(target).cuda()
        mu, sigma = [torch.tensor(cfg[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]
        scores = torch.zeros(2, device="cuda", dtype=torch.long)
        with torch.autocast("cuda"):
            for i in range(0, len(pix), cfg["batch"]):
                sl = slice(i, i+cfg["batch"])
                x = torch.from_numpy(pix[sl]).cuda().float().div_(255).sub_(mu).div_(sigma)
                logits = net(x.contiguous(memory_format=torch.channels_last))
                if not logits.isfinite().all():
                    raise FloatingPointError("Invalid final logits")
                good = logits.topk(5, dim=1).indices.eq(labels[sl, None])
                scores += torch.stack((good[:, 0].sum(), good.any(1).sum()))
        top1, top5 = [100*n/len(labels) for n in scores.tolist()]
        save(result_file, dict(**selection, params=common.count_params(net), test_top1=top1, test_top5=top5,
                               mean=cfg["mean"], std=cfg["std"], arch=cfg["arch"], teacher=cfg["teacher"]))
    return json.loads(result_file.read_text())


def main(name):
    handoff = STUDENTS.parent/"teachers"/"wrn40_10"/"manager"/"request.json"
    if handoff.exists():
        if (handoff.parent/"cancelled.json").exists():
            return
        from temperature_trial import OUT as temperature_dir
        if not (temperature_dir/"result.json").exists():
            from temperature_trial import after_required
            after_required()
        from wrn_queue import STATUS, run
        while True:
            try:
                with lock(STATUS.parent):
                    run()
                    return
            except OSError as error:
                if error.errno != 13:
                    raise
                if STATUS.exists():
                    stage = json.loads(STATUS.read_text())["stage"]
                    if stage == "completed":
                        return
                    if stage == "failed":
                        raise RuntimeError("WRN supervisor failed")
                time.sleep(15)
    cuda()
    with lock(STUDENTS / "campaign"):
        if (STUDENTS / "campaign_result.json").exists():
            return
        from stages import campaign
        chosen = campaign(name)
        from gpu_bench import cap
        cap()
        loaded = inputs(name)
        if chosen["val_top1"] > 77.74:
            result = finalize(chosen, loaded)
            if result["test_top1"] > 76.85:
                from release import publish
                publish(result)
        else:
            result = dict(key=chosen["key"], val_top1=chosen["val_top1"], previous_val_top1=77.74)
        save(STUDENTS / "campaign_result.json", result)
        log(STUDENTS, str(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--campaign", action="store_true")
    mode.add_argument("--arch", choices=("sep131", "wrn38", "dense24", "inverted", "resnext", "sep_deep"))
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--alpha", type=float, choices=(0.7, 0.9), default=0.7)
    p.add_argument("--method", choices=("kl", "dkd"), default="kl")
    options = p.parse_args()
    if options.campaign:
        main(options.model)
    else:
        cuda()
        with lock(STUDENTS / "campaign"):
            loaded = inputs(options.model)
            trial(options.model, options.arch, options.alpha, loaded[1]["temperature"], options.epochs,
                  loaded, options.method)

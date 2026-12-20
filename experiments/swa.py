import argparse, copy, importlib.util, json, math, random, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--starts", default="101,141,171,191", help="с каких эпох копить среднее")
p.add_argument("--epochs", type=int, default=200, help="200 = как у рекорда; другое только для проверки кода")
args = p.parse_args()
seed, epochs, budget, arch = args.seed, args.epochs, 1000, "axial"
starts = sorted(int(s) for s in args.starts.split(","))
name = f"p1k_axial_e{epochs}_s{seed}_from300_gce05_swa"
control_dir = S.OUT / f"p1k_axial_e{epochs}_s{seed}_from300_gce05"
folder = S.OUT / name
folder.mkdir(parents=True, exist_ok=True)


def say(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
    print(line, flush=True)
    with (folder / "log.txt").open("a", encoding="utf-8") as f:
        print(line, file=f)


@torch.no_grad()
def recompute_bn(model, data):
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.train()
    for rows in torch.arange(len(data["train"]), device="cuda").split(256):
        x, _, _, _ = S.training_batch(rows, data, None, False)
        model(x)
    return len(bns)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA недоступна")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    raw = S.dataset()
    data = S.load_data(raw)
    groups = raw[-1]

    torch.manual_seed(seed)
    model = S.build(budget, arch, groups).to("cuda", memory_format=torch.channels_last)
    params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    assert params == 992, params
    batch, lr = 256, 0.003
    opt = S.make_optimizer(model, False, lr)
    scaler = torch.amp.GradScaler("cuda", enabled=False, init_scale=4096.)
    steps = math.ceil(len(data["train"]) / batch)
    schedule = dict(next_step=0, total_steps=steps * epochs, warmup_steps=0)
    torch.manual_seed(seed + 10000); np.random.seed(seed); random.seed(seed)
    origin = S.tiny_source(model, data, seed, arch)
    say(f"{name}: старт от {origin['file']} (вал. {origin['val_single']}%), SWA с эпох {starts}")

    sums = {s: None for s in starts}
    counts = {s: 0 for s in starts}
    best_val, best_epoch, history = -1., 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        for rows in torch.randperm(len(data["train"]), device="cuda").split(batch):
            factor = S.lr_factor(schedule["next_step"], schedule["total_steps"], schedule["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr * factor
            x, y, target, mix = S.training_batch(rows, data, None, False)
            opt.zero_grad(set_to_none=True)
            loss = S.objective(model(x), y, target, 0., 4., "axial_gce", 0., mix)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            schedule["next_step"] += 1
        val, top5 = S.validate(model, data, False, 128)
        if val > best_val:
            best_val, best_epoch = val, epoch
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_single": val}, folder / "best.pt")
        with torch.no_grad():
            for s in starts:
                if epoch >= s:
                    cur = {k: v.detach().double() for k, v in model.named_parameters()}
                    sums[s] = cur if sums[s] is None else {k: sums[s][k] + cur[k] for k in cur}
                    counts[s] += 1
        history.append(dict(epoch=epoch, val=val, top5=top5, sec=round(time.monotonic() - t0, 2)))
        if epoch % 10 == 0 or epoch == epochs:
            say(f"эпоха {epoch}/{epochs}: вал. {val}% (лучшая {best_val}% на {best_epoch})")

    control = json.loads((control_dir / "result.json").read_text(encoding="utf-8"))
    repro = round(best_val - control["val_single"], 2)
    say(f"обычный лучший чекпойнт: {best_val}% (эп. {best_epoch}); контроль {control['val_single']}% "
        f"(эп. {control['best_epoch']}); расхождение {repro:+.2f} п.п.")

    swa = {}
    for s in starts:
        m = copy.deepcopy(model)
        with torch.no_grad():
            named = dict(m.named_parameters())
            for k, v in sums[s].items():
                named[k].copy_((v / counts[s]).to(named[k].dtype))
        nbn = recompute_bn(m, data)
        v, t5 = S.validate(m, data, False, 128)
        swa[s] = dict(val=v, top5=t5, epochs_averaged=counts[s])
        torch.save({"state_dict": m.state_dict(), "swa_start": s, "val_single": v, "params": params,
                    "mean": data["mean"].flatten().tolist(), "std": data["std"].flatten().tolist()},
                   folder / f"swa_from{s}.pt")
        say(f"SWA с эпохи {s} ({counts[s]} эп., BN пересчитан в {nbn} слоях): вал. {v}% "
            f"({v - control['val_single']:+.2f} п.п. к контролю)")

    pick = max(swa, key=lambda s: swa[s]["val"])
    result = dict(name=name, seed=seed, params=params, control=control["val_single"],
                  control_epoch=control["best_epoch"], reproduced=best_val, reproduced_epoch=best_epoch,
                  reproduction_gap_pp=repro, swa=swa, best_swa_start=pick,
                  best_swa_val=swa[pick]["val"], delta_vs_control_pp=round(swa[pick]["val"] - control["val_single"], 2),
                  test_single=None, history=history)
    (folder / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    say(f"ИТОГ сид {seed}: лучший SWA (с эп. {pick}) {swa[pick]['val']}% против контроля "
        f"{control['val_single']}% → {result['delta_vs_control_pp']:+.2f} п.п.")


if __name__ == "__main__":
    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"):
        main()

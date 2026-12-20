import argparse, importlib.util, json, math, random, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py")
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)

CFG = {
    "fx8": dict(c=8, per_block=False, shared_stem=False),
    "fx10": dict(c=10, per_block=True, shared_stem=False),
    "fx12": dict(c=12, per_block=False, shared_stem=True),
}


class Axial(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.vertical = nn.Parameter(torch.randn(c, 1, 5, 1) * .15)
        self.horizontal = nn.Parameter(torch.randn(c, 1, 1, 3) * .15)
        with torch.no_grad():
            self.vertical[:, :, 2, 0] += .6
            self.horizontal[:, :, 0, 2] += .6

    def forward(self, x):
        h = self.horizontal
        return F.conv2d(x, self.vertical * torch.cat((h, h[..., :2].flip(-1)), -1), padding=2, groups=self.c)


class FixedAxial(nn.Module):
    def __init__(self, groups, c, per_block, shared_stem):
        super().__init__()
        assert c % 2 == 0 and (3 * c // 2) % 3 == 0
        self.c, f = c, 3 * c // 2
        self.color = nn.Conv2d(3, c, 1, bias=False)
        self.stem_filter = Axial(c)
        self.filters = nn.ModuleList(Axial(c) for _ in range(3)) if per_block else None
        self.shared = None if (per_block or shared_stem) else Axial(c)
        self.shared_stem = shared_stem
        self.stem_norm = nn.BatchNorm2d(c, affine=False)
        self.mixes = nn.ModuleList(nn.Conv2d(c, c, 1, bias=False) for _ in range(3))
        self.norms = nn.ModuleList(nn.BatchNorm2d(c, affine=False) for _ in range(3))
        self.output_norm = nn.BatchNorm1d(f, affine=False)
        self.stats = nn.ModuleList(nn.BatchNorm1d(3 * c, affine=False) for _ in range(4))
        self.group_weights = nn.Parameter(torch.randn(20, f) * 0.25)
        self.gates = nn.Parameter(torch.zeros(4, 2))
        g = torch.Generator().manual_seed(0)
        self.register_buffer("class_codes", torch.randn(100, f // 3, generator=g) * 0.4)
        self.register_buffer("groups", groups.clone())

    def block_filter(self, i):
        if self.filters is not None:
            return self.filters[i]
        return self.stem_filter if self.shared_stem else self.shared

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.stem_norm(self.stem_filter(self.color(x)))), 2)
        maps = [x]
        for i, (norm, mix) in enumerate(zip(self.norms, self.mixes)):
            x = F.avg_pool2d(F.relu(x + norm(mix(F.relu(self.block_filter(i)(x))))), 2)
            maps.append(x)
        group = self.group_weights[self.groups]
        w = self.class_codes
        fine = torch.cat((w, w.square(), w * w.roll(1, dims=1)), dim=1)
        half = self.c // 2
        top_bottom = (x[:, :half, 0] - x[:, :half, 1]).mean(dim=2)
        feats = self.output_norm(torch.cat((x.mean(dim=(2, 3)), top_bottom), 1))
        logits = F.linear(feats, group + fine)
        for i, (layer, norm) in enumerate(zip(maps, self.stats)):
            top, bottom = layer.chunk(2, dim=2)
            std, mean = torch.std_mean(layer, dim=(2, 3), unbiased=False)
            a, b = norm(torch.cat((mean, std, (top - bottom).mean(dim=(2, 3))), 1)).chunk(2, dim=1)
            logits = logits + self.gates[i, 0] * F.linear(a, (group + fine).roll(i + 1, dims=1))
            logits = logits + self.gates[i, 1] * F.linear(b, group.roll(2 * i, dims=1) * fine)
        return logits


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


def build(arch, groups):
    m = FixedAxial(groups, **CFG[arch])
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 0 < n <= 1000, (arch, n)
    return m, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(CFG), required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gce", action="store_true", help="этап GCE q=0.5 от лучшего CE на 300 эпохах")
    a = ap.parse_args()
    if a.gce and a.epochs != 200:
        ap.error("GCE-этап — 200 эпох, как у рекорда")
    name = f"p1k_{a.arch}_e{a.epochs}_s{a.seed}" + ("_from300_gce05" if a.gce else "")
    folder = S.OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    if (folder / "result.json").exists():
        print("уже посчитано:", folder / "result.json"); return

    def say(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        print(line, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as fh:
            print(line, file=fh)

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    raw = S.dataset(); data = S.load_data(raw); groups = raw[-1]

    torch.manual_seed(a.seed)
    model, params = build(a.arch, groups)
    model = model.to("cuda", memory_format=torch.channels_last)
    batch, lr, epochs = 256, 0.003, a.epochs
    method = "axial_gce" if a.gce else "kd"
    opt = S.make_optimizer(model, False, lr)
    steps = math.ceil(len(data["train"]) / batch)
    schedule = dict(next_step=0, total_steps=steps * epochs, warmup_steps=0)
    config = dict(arch=a.arch, spec=CFG[a.arch], params=params, epochs=epochs, seed=a.seed, split_seed=42,
                  batch=batch, lr=lr, optimizer="AdamW", wd=0.001, method=method, augmentation="weak",
                  fixed_codes="randn(100,f/3), seed 0, x0.4, buffer")
    torch.manual_seed(a.seed + 10000); np.random.seed(a.seed); random.seed(a.seed)
    epoch, best_val, best_epoch, history, origin = 0, -1., 0, [], None
    if a.gce:
        src = S.OUT / f"p1k_{a.arch}_e300_s{a.seed}" / "best.pt"
        if not last.exists():
            ck = torch.load(src, map_location="cpu", weights_only=True)
            assert ck["config"]["arch"] == a.arch and ck["config"]["epochs"] == 300 and ck["config"]["method"] == "kd"
            model.load_state_dict(ck["state_dict"])
            v, _ = S.validate(model, data, False, 128)
            origin = dict(file=str(src.relative_to(S.PROJECT)), epoch=ck["epoch"], val_single=v)
            say(f"GCE от {origin}")
    if last.exists():
        sv = torch.load(last, map_location="cpu", weights_only=True)
        if sv["config"] != config:
            raise SystemExit("параметры отличаются от сохранённых в last.pt")
        model.load_state_dict(sv["state_dict"]); opt.load_state_dict(sv["optimizer"])
        epoch, schedule = sv["epoch"], sv["scheduler"]
        best_val, best_epoch, history, origin = sv["best_val"], sv["best_epoch"], sv["history"], sv["origin"]
        restore_rng(sv["rng"])
        say(f"продолжаю с эпохи {epoch + 1}")
    say(f"{name}: {params} обучаемых параметров, коды классов — буфер {tuple(model.class_codes.shape)}")

    for epoch in range(epoch + 1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        for rows in torch.randperm(len(data["train"]), device="cuda").split(batch):
            factor = S.lr_factor(schedule["next_step"], schedule["total_steps"], schedule["warmup_steps"])
            for g in opt.param_groups:
                g["lr"] = lr * factor
            x, y, target, mix = S.training_batch(rows, data, None, False)
            opt.zero_grad(set_to_none=True)
            loss = S.objective(model(x), y, target, 0., 4., method, 0., mix)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward(); opt.step()
            schedule["next_step"] += 1
        val, top5 = S.validate(model, data, False, 128)
        if val > best_val:
            best_val, best_epoch = val, epoch
        history.append(dict(epoch=epoch, val=val, top5=top5, sec=round(time.monotonic() - t0, 2)))
        snap = dict(epoch=epoch, config=config, params=params, state_dict=model.state_dict(),
                    optimizer=opt.state_dict(), scheduler=schedule, rng=S.rng_state(), best_val=best_val,
                    best_epoch=best_epoch, history=history, origin=origin, val_single=val,
                    mean=data["mean"].flatten().tolist(), std=data["std"].flatten().tolist())
        S.atomic(last, lambda f: torch.save(snap, f))
        if best_epoch == epoch:
            S.atomic(best, lambda f: torch.save(snap, f))
        if epoch % 10 == 0 or epoch == epochs:
            say(f"эпоха {epoch}/{epochs}: вал. {val}% (лучшая {best_val}% на {best_epoch}), {history[-1]['sec']} с/эп")

    ctrl_name = f"p1k_axial_e{epochs}_s{a.seed}" + ("_from300_gce05" if a.gce else "")
    ctrl_file = S.OUT / ctrl_name / "result.json"
    control = json.loads(ctrl_file.read_text(encoding="utf-8"))["val_single"] if ctrl_file.exists() else None
    delta = None if control is None else round(best_val - control, 2)
    result = dict(name=name, params=params, config=config, best_epoch=best_epoch, val_single=best_val,
                  control=ctrl_name, control_val=control, delta_pp=delta, test_single=None, origin=origin,
                  minutes=round(sum(h["sec"] for h in history) / 60, 1))
    result["sha256"] = S.sha256(best)
    S.atomic(folder / "result.json", lambda f: f.write(json.dumps(result, indent=2, ensure_ascii=False).encode()))
    say(f"ИТОГ {name}: вал. {best_val}% (эп. {best_epoch}); контроль Axial Mirror {control}% → "
        f"{'нет контроля' if delta is None else f'{delta:+.2f} п.п.'}")


if __name__ == "__main__":
    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"):
        main()

import argparse, importlib.util, json, math, random, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.func import functional_call

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py")
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)

MIX = {"color": ("stem.0.weight", 16), "mix0": ("mixes.0.weight", 32),
       "mix1": ("mixes.1.weight", 32), "mix2": ("mixes.2.weight", 32)}
HEAD = {"codes": ("class_weights", 16), "groups": ("group_weights", 48)}
VARIANTS = {"ex_mix": MIX, "ex_head": HEAD, "ex_all": {**MIX, **HEAD}}


class Expanded(nn.Module):
    def __init__(self, base, spec, seed):
        super().__init__()
        self.base, self.names = base, {}
        g = torch.Generator().manual_seed(1000 + seed)
        self.U, self.V = nn.ParameterDict(), nn.ParameterDict()
        params = dict(base.named_parameters())
        for key, (name, r) in spec.items():
            w = params[name].detach()
            shape = tuple(w.shape)
            m = w.reshape(shape[0], -1)
            P, s, Qt = torch.linalg.svd(m, full_matrices=False)
            k = s.numel()
            R, _ = torch.linalg.qr(torch.randn(r, k, generator=g))
            root = s.sqrt()
            self.U[key] = nn.Parameter((P * root) @ R.T)
            self.V[key] = nn.Parameter(R @ (root[:, None] * Qt))
            params[name].requires_grad_(False)
            self.names[key] = (name, shape)

    def merged(self):
        return {name: (self.U[k] @ self.V[k]).reshape(shape) for k, (name, shape) in self.names.items()}

    def forward(self, x):
        p = {n: q for n, q in self.base.named_parameters()}
        p.update(self.merged())
        return functional_call(self.base, p, (x,))

    @torch.no_grad()
    def fold(self):
        for name, w in self.merged().items():
            dict(self.base.named_parameters())[name].copy_(w)
        return self.base


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


def run(a):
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
    base = S.build(1000, "axial", groups)
    final_params = sum(p.numel() for p in base.parameters())
    assert final_params == 992, final_params
    model = Expanded(base, VARIANTS[a.arch], a.seed).to("cuda", memory_format=torch.channels_last)
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batch, lr, epochs = 256, 0.003, a.epochs
    method = "axial_gce" if a.gce else "kd"
    opt = S.make_optimizer(model, False, lr)
    steps = math.ceil(len(data["train"]) / batch)
    schedule = dict(next_step=0, total_steps=steps * epochs, warmup_steps=0)
    config = dict(arch=a.arch, expanded={k: list(v) for k, v in VARIANTS[a.arch].items()}, final_params=final_params,
                  train_params=train_params, epochs=epochs, seed=a.seed, split_seed=42, batch=batch, lr=lr,
                  optimizer="AdamW", wd=0.001, method=method, augmentation="weak")
    torch.manual_seed(a.seed + 10000); np.random.seed(a.seed); random.seed(a.seed)
    epoch, best_val, best_epoch, history, origin = 0, -1., 0, [], None
    if a.gce and not last.exists():
        src = S.OUT / f"p1k_{a.arch}_e300_s{a.seed}" / "best.pt"
        ck = torch.load(src, map_location="cpu", weights_only=True)
        assert ck["config"]["arch"] == a.arch and ck["config"]["epochs"] == 300 and ck["config"]["method"] == "kd"
        model.load_state_dict(ck["expanded_state"])
        v, _ = S.validate(model, data, False, 128)
        origin = dict(file=str(src.relative_to(S.PROJECT)), epoch=ck["epoch"], val_single=v)
        say(f"GCE от {origin}")
    if last.exists():
        sv = torch.load(last, map_location="cpu", weights_only=True)
        if sv["config"] != config:
            raise SystemExit("параметры отличаются от сохранённых в last.pt")
        model.load_state_dict(sv["expanded_state"]); opt.load_state_dict(sv["optimizer"])
        epoch, schedule = sv["epoch"], sv["scheduler"]
        best_val, best_epoch, history, origin = sv["best_val"], sv["best_epoch"], sv["history"], sv["origin"]
        restore_rng(sv["rng"])
        say(f"продолжаю с эпохи {epoch + 1}")
    say(f"{name}: при обучении {train_params} чисел, итоговая модель {final_params} параметров")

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
        snap = dict(epoch=epoch, config=config, expanded_state=model.state_dict(), optimizer=opt.state_dict(),
                    scheduler=schedule, rng=S.rng_state(), best_val=best_val, best_epoch=best_epoch,
                    history=history, origin=origin, val_single=val,
                    mean=data["mean"].flatten().tolist(), std=data["std"].flatten().tolist())
        S.atomic(last, lambda f: torch.save(snap, f))
        if best_epoch == epoch:
            S.atomic(best, lambda f: torch.save(snap, f))
        if epoch % 10 == 0 or epoch == epochs:
            say(f"эпоха {epoch}/{epochs}: вал. {val}% (лучшая {best_val}% на {best_epoch}), {history[-1]['sec']} с/эп")

    ck = torch.load(best, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["expanded_state"]); model.eval()
    with torch.no_grad():
        xs = S.normalize(data["images"][data["val"][:512]], data)
        before = model(xs)
        plain = model.fold().eval()
        gap = (plain(xs) - before).abs().max().item()
    plain_params = sum(p.numel() for p in plain.parameters())
    for p in plain.parameters():
        p.requires_grad_(True)
    v_plain, t_plain = S.validate(plain, data, False, 128)
    assert plain_params == 992 and gap < 1e-3 and abs(v_plain - best_val) <= 0.1, (plain_params, gap, v_plain, best_val)
    ck.update(state_dict=plain.state_dict(), params=plain_params, folded_check=dict(max_logit_gap=gap, val=v_plain))
    S.atomic(best, lambda f: torch.save(ck, f))

    ctrl_name = f"p1k_axial_e{epochs}_s{a.seed}" + ("_from300_gce05" if a.gce else "")
    ctrl_file = S.OUT / ctrl_name / "result.json"
    control = json.loads(ctrl_file.read_text(encoding="utf-8"))["val_single"] if ctrl_file.exists() else None
    delta = None if control is None else round(best_val - control, 2)
    result = dict(name=name, params=plain_params, train_params=train_params, config=config, best_epoch=best_epoch,
                  val_single=best_val, val_folded=v_plain, max_logit_gap=gap, control=ctrl_name, control_val=control,
                  delta_pp=delta, test_single=None, origin=origin,
                  minutes=round(sum(h["sec"] for h in history) / 60, 1))
    result["sha256"] = S.sha256(best)
    S.atomic(folder / "result.json", lambda f: f.write(json.dumps(result, indent=2, ensure_ascii=False).encode()))
    say(f"ИТОГ {name}: вал. {best_val}% (эп. {best_epoch}), после сворачивания {v_plain}% и {plain_params} параметров; "
        f"контроль Axial Mirror {control}% → {'нет контроля' if delta is None else f'{delta:+.2f} п.п.'}")


def screen(archs, seeds, epochs):
    for seed in seeds:
        for arch in archs:
            code = subprocess.call([sys.executable, "-u", str(Path(__file__).resolve()), "--arch", arch,
                                    "--epochs", str(epochs), "--seed", str(seed)], cwd=HERE)
            if code:
                sys.exit(f"{arch} сид {seed}: код выхода {code} (75 — видеокарта занята)")
    print(f"\nСводка, {epochs} эпох CE (контроль — Axial Mirror той же длины и сида):")
    for arch in archs:
        cells, deltas = [], []
        for seed in seeds:
            f = HERE / "results" / f"p1k_{arch}_e{epochs}_s{seed}" / "result.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                d = r["delta_pp"]
                cells.append(f"сид {seed}: {r['val_single']:.2f} ({'?' if d is None else f'{d:+.2f}'})")
                if d is not None:
                    deltas.append(d)
        mean = f"{sum(deltas) / len(deltas):+.2f}" if deltas else "—"
        print(f"{arch:8} " + "; ".join(cells) + f"; средняя разница {mean}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(VARIANTS))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gce", action="store_true")
    ap.add_argument("--screen", action="store_true", help="ex_mix, ex_head, ex_all; сиды из --seeds")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--archs", nargs="+", default=["ex_mix", "ex_head", "ex_all"])
    a = ap.parse_args()
    if a.screen:
        screen(a.archs, a.seeds, a.epochs)
    else:
        if not a.arch:
            ap.error("нужен --arch или --screen")
        if a.gce and a.epochs != 200:
            ap.error("GCE-этап — 200 эпох, как у рекорда")
        with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"):
            run(a)

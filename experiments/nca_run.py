import argparse, importlib.util, json, random, types
from datetime import datetime
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
S.PAUSE = HERE / "results" / "_nca_never_paused"
S.TRAIN_STOP = datetime(2030, 1, 1, tzinfo=S.TZ)


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    torch.cuda.set_rng_state(st["cuda"])


S.restore_rng = restore_rng


class NCAMirror(S.MirrorNet):
    def __init__(self, groups, reps):
        super().__init__(groups, alive=True)
        self.stem[1] = S.AxialFilter()
        self.spatial = S.AxialFilter()
        self.reps = reps
        self.rep_norms = nn.ModuleList(nn.ModuleList(nn.BatchNorm2d(8, affine=False) for _ in range(reps))
                                       for _ in range(3))

    def forward(self, x):
        x = F.relu(self.stem_norm(self.stem(x)))
        maps = []
        for i, mix in enumerate(self.mixes):
            for r in range(self.reps):
                x = F.relu(x + self.rep_norms[i][r](mix(self.activate(self.spatial(x), i))))
            maps.append(x)
            x = F.avg_pool2d(x, 2)
        maps.append(x)
        return self.head(F.avg_pool2d(x, 2), maps)


_orig_build = S.build


def build(budget, arch, groups):
    if budget == 1000 and arch.startswith("nca_r"):
        return NCAMirror(groups, int(arch[len("nca_r"):]))
    return _orig_build(budget, arch, groups)


S.build = build


def job(name, arch, epochs, seed):
    return types.SimpleNamespace(name=name, budget=1000, arch=arch, epochs=epochs, seed=seed, cached=False,
                                 local=False, mixup=False, alpha=0., temperature=4., method="kd", low_memory=False)


def run(args, raw, data):
    folder = S.OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        return

    def say(message):
        line = datetime.now(S.TZ).isoformat(timespec="seconds") + " " + message
        print(line, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as handle:
            print(line, file=handle)

    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock(args.name + ".lock"):
        S.train(args, folder, data, None, raw[-1], say)


def val(name):
    f = S.OUT / name / "result.json"
    return json.loads(f.read_text(encoding="utf-8"))["val_single"] if f.exists() else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="+", default=["nca_r1", "nca_r2", "nca_r3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="по умолчанию: 42, затем 43 и 44 для лучшего")
    ap.add_argument("--epochs", type=int, default=100, help="длина короткого отбора")
    ap.add_argument("--full-epochs", type=int, default=600)
    ap.add_argument("--full-gce", type=int, default=200)
    ap.add_argument("--full-seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--no-full", action="store_true", help="только короткий отбор")
    ap.add_argument("--deadline", default="2026-12-16T09:45", help="время остановки обучения (Ташкент)")
    ap.add_argument("--test", nargs="*", default=["p1k_axial_e600_s*", "p1k_nca_r*"],
                    help="шаблоны папок, для которых в конце посчитать тест (пусто — не считать)")
    a = ap.parse_args()
    S.TRAIN_STOP = datetime.fromisoformat(a.deadline).replace(tzinfo=S.TZ)
    _o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py")
    O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)

    def test_now(run_name):
        folder = S.OUT / run_name
        if not (folder / "result.json").exists() or (folder / "official_test.json").exists():
            return
        try:
            with S.exclusive_lock("official_small.lock"):
                O.evaluate(vars(S), folder, json.loads((folder / "result.json").read_text(encoding="utf-8")),
                           data, raw[-1], None)
        except Exception as error:
            print("тест не посчитан:", run_name, error, flush=True)

    def stopped():
        return datetime.now(S.TZ) >= S.TRAIN_STOP

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    raw = S.dataset(); data = S.load_data(raw)
    for arch in a.archs:
        m = NCAMirror(raw[-1], int(arch[len("nca_r"):]))
        print(f"{arch}: {sum(p.numel() for p in m.parameters() if p.requires_grad)} обучаемых параметров", flush=True)

    def name(arch, seed):
        return f"p1k_{arch}_e{a.epochs}_s{seed}"

    def ctrl(seed):
        return val(f"p1k_axial_e{a.epochs}_s{seed}")

    plan = [(arch, s) for s in (a.seeds or [42]) for arch in a.archs]
    def safe_run(j):
        if stopped():
            return False
        try:
            run(j, raw, data)
        except SystemExit as e:
            if e.code == 76:
                print("остановлено по сроку", a.deadline, flush=True)
                return False
            raise
        test_now(j.name)
        return True

    for arch, seed in plan:
        print(f"\n=== {arch}, сид {seed}, {a.epochs} эп. ===", flush=True)
        safe_run(job(name(arch, seed), arch, a.epochs, seed))
    full = []
    if a.seeds is None and not a.no_full:
        scored = [(val(name(arch, 42)), arch) for arch in a.archs if val(name(arch, 42)) is not None]
        if scored:
            best_val, best = max(scored)
            print(f"\nлучший вариант на сиде 42: {best} (вал. {best_val:.2f}%, Axial Mirror {ctrl(42)}%)", flush=True)
            for seed in a.full_seeds:
                ce = f"p1k_{best}_e{a.full_epochs}_s{seed}"
                gce = f"{ce}_g05e{a.full_gce}"
                print(f"\n=== полный цикл {best}, сид {seed}: {a.full_epochs} CE + {a.full_gce} GCE ===", flush=True)
                if not safe_run(job(ce, best, a.full_epochs, seed)):
                    break
                g = job(gce, best, a.full_gce, seed)
                g.method = "final05"
                if not safe_run(g):
                    break
                full.append((seed, ce, gce))
    print(f"\nСводка: клеточный автомат против Axial Mirror, {a.epochs} эп. CE (val):")
    for arch in a.archs:
        cells, diffs = [], []
        for seed in (42, 43, 44, 45):
            v, c = val(name(arch, seed)), ctrl(seed)
            if v is None:
                continue
            d = None if c is None else v - c
            if d is not None:
                diffs.append(d)
            cells.append(f"сид {seed}: {v:.2f}" + ("" if d is None else f" ({d:+.2f})"))
        if cells:
            print(f"  {arch}: " + "; ".join(cells) + (f"; средняя разница {np.mean(diffs):+.2f}" if diffs else ""))
    if full:
        print(f"\nПолный цикл ({a.full_epochs} CE + {a.full_gce} GCE) против Axial Mirror с тем же циклом (val):")
        for seed, ce, gce in full:
            base = val(f"p1k_axial_e{a.full_epochs}_s{seed}_g05e{a.full_gce}")
            v = val(gce)
            print(f"  сид {seed}: CE {val(ce)}, GCE {v}; Axial Mirror {base}"
                  + ("" if v is None or base is None else f" ({v - base:+.2f})"))

    if a.test:
        _o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py")
        O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)
        rows = []
        with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("official_small.lock"):
            for pattern in a.test:
                for f in sorted(S.OUT.glob(pattern + "/result.json")):
                    folder = f.parent
                    path = folder / "official_test.json"
                    try:
                        if not path.exists():
                            O.evaluate(vars(S), folder, json.loads(f.read_text(encoding="utf-8")), data, raw[-1], None)
                        t = json.loads(path.read_text(encoding="utf-8"))
                        rows.append((folder.name, t["val_single"], t["test_single"]))
                    except Exception as error:
                        print("тест не посчитан:", folder.name, error, flush=True)
        print("\nОфициальный тест всех прогонов ночи:")
        for n, v, t in rows:
            print(f"  {n}: val {v:.2f}%, тест {t:.2f}%")

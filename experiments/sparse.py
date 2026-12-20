import argparse, importlib.util, json, math, random, runpy, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)

BASES = {"2k": (2000, "a3_axis_14_3_3_55_21_7_relu_base_poly"),
         "3.5k": (3500, "a3_axis_20_3_3_55_30_13_relu_base_poly"),
         "5k": (5000, "a3_axis_28_3_3_55_39_13_relu_base_poly"),
         "10k": (10000, "a3_axis_46_3_3_55_57_16_relu_base_poly"),
         "5k_factor": (5000, "222")}
AXIS = runpy.run_path(str(HERE.parent / "core" / "axis_models.py"))["build"]


def build(budget, arch, groups):
    return AXIS(arch, groups) if arch.startswith("a3_") else S.build(budget, arch, groups)
AXIAL_VAL_100, AXIAL_TEST_100, AXIAL_TEST_FINAL = 19.32, 18.61, 23.00


def nonzero_budget(model, masks):
    dense_1d = sum(p.numel() for p in model.parameters() if p.requires_grad and p.ndim <= 1)
    return dense_1d + int(sum(m.sum().item() for m in masks))


def run(base, a, raw, data, test_set):
    budget, arch = BASES[base]
    dev = "cuda"
    torch.manual_seed(a.seed)
    model = build(budget, arch, raw[-1]).to(dev, memory_format=torch.channels_last)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    W = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    n_1d = total - sum(p.numel() for p in W)
    n_w = sum(p.numel() for p in W)
    keep_final = a.target - n_1d
    assert keep_final > 0, f"одномерных параметров ({n_1d}) больше бюджета {a.target}"
    masks = [torch.ones_like(p) for p in W]
    print(f"\n=== база {base}: {arch}, {total} параметров ({n_w} в матрицах, {n_1d} одномерных); "
          f"оставим {keep_final} ненулевых весов ({100 * keep_final / n_w:.1f}% матриц) ===", flush=True)

    lr, batch, epochs = 0.005, 256, a.epochs
    opt = S.make_optimizer(model, False, lr)
    steps = math.ceil(len(data["train"]) / batch)
    total_steps, step = steps * epochs, 0
    p0, p1 = max(1, int(epochs * 0.1)), max(2, int(epochs * 0.7))
    torch.manual_seed(a.seed + 10000); np.random.seed(a.seed); random.seed(a.seed)
    best_val, best_epoch, best_state, history = -1., 0, None, []
    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        for rows in torch.randperm(len(data["train"]), device=dev).split(batch):
            for g in opt.param_groups:
                g["lr"] = lr * S.lr_factor(step, total_steps, 0)
            x, y, target, mix = S.training_batch(rows, data, None, False)
            opt.zero_grad(set_to_none=True)
            loss = S.objective(model(x), y, target, 0., 4., "kd", 0., mix)
            loss.backward(); opt.step(); step += 1
            with torch.no_grad():
                for p, m in zip(W, masks):
                    p.mul_(m)
        if p0 <= epoch <= p1:
            frac = (epoch - p0) / max(1, p1 - p0)
            keep = int(keep_final + (n_w - keep_final) * (1 - frac) ** 3)
            with torch.no_grad():
                scores = torch.cat([(p.abs() * m).flatten() for p, m in zip(W, masks)])
                thr = torch.topk(scores, keep, sorted=True).values[-1]
                for p, m in zip(W, masks):
                    m.copy_(((p.abs() >= thr) & (m > 0)).float())
                    p.mul_(m)
        val, top5 = S.validate(model, data, False, 128)
        nz = nonzero_budget(model, masks)
        if epoch > p1 and nz <= a.target and val > best_val:
            best_val, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, val=val, nonzero=nz, sec=round(time.monotonic() - t0, 2)))
        if epoch % 10 == 0 or epoch == epochs:
            print(f"эпоха {epoch}/{epochs}: вал. {val}%, ненулевых {nz}, {history[-1]['sec']} с/эп", flush=True)

    model.load_state_dict(best_state)
    ce_val, _ = S.validate(model, data, False, 128)
    ce_test, _ = S.validate(model, test_set, False, 128)
    ce_epoch = best_epoch
    print(f"после CE: вал. {ce_val}%, тест {ce_test}% (эп. {ce_epoch})", flush=True)
    if a.gce:
        opt = S.make_optimizer(model, False, lr)
        total_steps, step = steps * a.gce, 0
        torch.manual_seed(a.seed + 20000)
        best_val, best_epoch = -1., 0
        for epoch in range(1, a.gce + 1):
            t0 = time.monotonic()
            model.train()
            for rows in torch.randperm(len(data["train"]), device=dev).split(batch):
                for g in opt.param_groups:
                    g["lr"] = lr * S.lr_factor(step, total_steps, 0)
                x, y, target, mix = S.training_batch(rows, data, None, False)
                opt.zero_grad(set_to_none=True)
                loss = S.objective(model(x), y, target, 0., 4., "axial_gce", 0., mix)
                loss.backward(); opt.step(); step += 1
                with torch.no_grad():
                    for p, m in zip(W, masks):
                        p.mul_(m)
            val, _ = S.validate(model, data, False, 128)
            if val > best_val:
                best_val, best_epoch = val, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history.append(dict(epoch=epochs + epoch, stage="gce", val=val, sec=round(time.monotonic() - t0, 2)))
            if epoch % 10 == 0 or epoch == a.gce:
                print(f"GCE эпоха {epoch}/{a.gce}: вал. {val}% (лучшая {best_val}%), {history[-1]['sec']} с/эп", flush=True)
        model.load_state_dict(best_state)
    nz = nonzero_budget(model, masks)
    check = sum(int((p != 0).sum()) for p in W) + n_1d
    assert nz <= a.target and check <= a.target, (nz, check)
    v, _ = S.validate(model, data, False, 128)
    t, t5 = S.validate(model, test_set, False, 128)
    out = S.OUT / f"sparse_{base}_e{epochs}{f'_gce{a.gce}' if a.gce else ''}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), masks=[m.cpu() for m in masks], arch=arch, budget=budget,
                    nonzero=nz), out / "best.pt")
    res = dict(base=base, arch=arch, dense_params=total, nonzero_params=nz, sparsity_pct=round(100 * (1 - nz / total), 1),
               epochs=epochs, gce_epochs=a.gce, seed=a.seed, best_epoch=best_epoch, val_single=v, test_single=t,
               test_top5=t5, ce_val=ce_val, ce_test=ce_test, ce_epoch=ce_epoch,
               history=history)
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"ИТОГ {base}: {nz} ненулевых из {total} ({res['sparsity_pct']}% нулей), "
          f"вал. {v}%, тест {t}% (Axial Mirror за 100 эп.: вал. {AXIAL_VAL_100}%, тест {AXIAL_TEST_100}%)", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", choices=list(BASES), default=["2k", "5k_factor"])
    ap.add_argument("--gce", type=int, default=0, help="эпох второго этапа GCE (0 — без него)")
    ap.add_argument("--deadline", default=None, help="не начинать новую базу после этого времени, напр. 2026-12-17T09:30")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    raw = S.dataset(); data = S.load_data(raw)
    test_set = O.images(vars(S), data)
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    results = []
    for b in a.base:
        done = S.OUT / f"sparse_{b}_e{a.epochs}{f'_gce{a.gce}' if a.gce else ''}_s{a.seed}" / "result.json"
        if done.exists():
            results.append(json.loads(done.read_text(encoding="utf-8"))); continue
        if a.deadline and datetime.now() >= datetime.fromisoformat(a.deadline):
            print(f"срок {a.deadline} прошёл — база {b} не начинается", flush=True); break
        results.append(run(b, a, raw, data, test_set))
    print(f"\nСводка, {a.epochs} эп., сид {a.seed} (лимит 1K по ненулевым весам):")
    print(f"  Axial Mirror 1K (обычная, 992 параметра), сид 42: 100 эп. CE — вал. {AXIAL_VAL_100}%, тест {AXIAL_TEST_100}%; "
          f"300 CE + 200 GCE — вал. 21.66%, тест 21.00%; итог 1K (сид 43) — тест {AXIAL_TEST_FINAL}%")
    for r in results:
        extra = f"; после CE: вал. {r['ce_val']}%, тест {r['ce_test']}%" if r.get("gce_epochs") else ""
        print(f"  разреженная из {r['base']} ({r['dense_params']} → {r['nonzero_params']} ненулевых): "
              f"вал. {r['val_single']}%, тест {r['test_single']}%{extra}")

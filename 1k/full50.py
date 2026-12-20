import argparse, importlib.util, json, math, random, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)


def stage(model, data, epochs, seed, method, say, tag):
    lr, batch = 0.003, 256
    opt = S.make_optimizer(model, False, lr)
    steps = math.ceil(len(data["train"]) / batch)
    total, step = steps * epochs, 0
    torch.manual_seed(seed + 10000); np.random.seed(seed); random.seed(seed)
    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        model.train()
        for rows in torch.randperm(len(data["train"]), device="cuda").split(batch):
            for g in opt.param_groups:
                g["lr"] = lr * S.lr_factor(step, total, 0)
            x, y, target, mix = S.training_batch(rows, data, None, False)
            opt.zero_grad(set_to_none=True)
            loss = S.objective(model(x), y, target, 0., 4., method, 0., mix)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward(); opt.step(); step += 1
        if epoch % 50 == 0 or epoch == epochs:
            say(f"{tag} эпоха {epoch}/{epochs}, loss {loss.item():.4f}, {time.monotonic() - t0:.1f} с/эп")


def test(model, test_set):
    t, t5 = S.validate(model, test_set, False, 128)
    return t, t5


def run_seed(seed, a, data, groups, test_set):
    folder = S.OUT / f"full50_axial_e300_g200_s{seed}"
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    def say(msg):
        line = datetime.now(S.TZ).isoformat(timespec="seconds") + f" сид {seed}: " + msg
        print(line, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as fh:
            print(line, file=fh)

    torch.manual_seed(seed)
    model = S.build(1000, "axial", groups).to("cuda", memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 992, params
    say(f"обучение на {len(data['train'])} картинках, {params} параметров")
    stage(model, data, a.ce, seed, "kd", say, "CE")
    ce_test, ce_top5 = test(model, test_set)
    torch.save(dict(state_dict=model.state_dict(), epoch=a.ce, seed=seed), folder / "ce_last.pt")
    say(f"после CE (последняя эпоха): тест {ce_test}%")
    stage(model, data, a.gce, seed, "axial_gce", say, "GCE")
    final, final5 = test(model, test_set)
    torch.save(dict(state_dict=model.state_dict(), params=params, seed=seed, train_images=len(data["train"]),
                    recipe=f"{a.ce} CE + {a.gce} GCE, последняя эпоха", mean=data["mean"].flatten().tolist(),
                    std=data["std"].flatten().tolist()), folder / "final.pt")
    f45 = S.OUT / f"p1k_axial_e200_s{seed}_from300_gce05" / "official_test.json"
    base = json.loads(f45.read_text(encoding="utf-8"))["test_single"] if f45.exists() else None
    res = dict(seed=seed, params=params, train_images=len(data["train"]), ce_test=ce_test, test_single=final,
               test_top5=final5, test_45k_same_seed=base, delta_vs_45k=None if base is None else round(final - base, 2),
               sha256=S.sha256(folder / "final.pt"), views=1, tta=False, ensemble=False, precision="float32",
               device=torch.cuda.get_device_name(), timestamp=datetime.now(S.TZ).isoformat(timespec="seconds"))
    (folder / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    say(f"ИТОГ: тест {final}% (top-5 {final5}%); на 45 000 этот сид дал {base}%"
        + ("" if base is None else f", разница {final - base:+.2f}"))
    return res


def summary(results):
    rows = sorted(results, key=lambda r: -r["test_single"])
    print(f"\nAxial Mirror на 50 000 картинках, 300 CE + 200 GCE, последняя эпоха; сидов: {len(rows)}")
    for r in rows:
        b, dlt = r["test_45k_same_seed"], r["delta_vs_45k"]
        tail = "" if dlt is None else f", {dlt:+.2f}"
        print(f"  сид {r['seed']:>3}: тест {r['test_single']:6.2f}%  (после CE {r['ce_test']:6.2f}%; на 45 000: {b}%{tail})")
    t = [r["test_single"] for r in rows]
    d = [r["delta_vs_45k"] for r in rows if r["delta_vs_45k"] is not None]
    print(f"среднее {np.mean(t):.2f}%, лучший {max(t):.2f}%" + (f"; средняя разница с 45 000: {np.mean(d):+.2f}" if d else ""))
    print("Рекорд 1K на 45 000 — 23.00% (сид 43).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 74)))
    ap.add_argument("--ce", type=int, default=300)
    ap.add_argument("--gce", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    pixels, labels, train, val, groups = S.dataset()
    all_ids = np.sort(np.concatenate([train, val]))
    assert len(all_ids) == 50000 and len(set(all_ids.tolist())) == 50000
    data = S.load_data((pixels, labels, all_ids, val, groups))
    test_set = O.images(vars(S), data)
    results = []
    with S.exclusive_lock("cuda0.worker.lock"):
        for seed in a.seeds:
            results.append(run_seed(seed, a, data, groups, test_set))
            summary(results)

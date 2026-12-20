import argparse, importlib.util, json, random, types
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py")
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)

S.PAUSE = HERE / "results" / "_seeds_never_paused"


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    torch.cuda.set_rng_state(st["cuda"])


S.restore_rng = restore_rng

_espec = importlib.util.spec_from_file_location("expand", HERE.parent / "experiments" / "expand.py")
E = importlib.util.module_from_spec(_espec); _espec.loader.exec_module(E)
LOGS = HERE.parent / "queue_logs"


def gce_val(arch, seed):
    f = S.OUT / f"p1k_{arch}_e200_s{seed}_from300_gce05" / "result.json"
    return json.loads(f.read_text(encoding="utf-8"))["val_single"] if f.exists() else None


def decide_recipe():
    path = LOGS / "axial_seeds_recipe.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["recipe"]
    pairs = {s: (gce_val("ex_head", s), gce_val("axial", s)) for s in (42, 43, 44)}
    deltas = [round(e - a, 2) for e, a in pairs.values() if e is not None and a is not None]
    recipe = "axial"
    if len(deltas) == 3 and sum(deltas) / 3 >= 0.3 and sum(d > 0 for d in deltas) >= 2:
        recipe = "ex_head"
    rec = dict(recipe=recipe, deltas_pp=deltas, mean_pp=round(sum(deltas) / len(deltas), 2) if deltas else None,
               rule="ex_head, если 3 полных пары, среднее >= +0.3 и минимум 2 из 3 в плюс",
               decided=datetime.now(S.TZ).isoformat(timespec="seconds"))
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"рецепт на ночь: {recipe}; разницы ex_head − Axial Mirror по сидам 42–44: {deltas}", flush=True)
    return recipe


def job(name, epochs, seed, method):
    return types.SimpleNamespace(name=name, budget=1000, arch="axial", epochs=epochs, seed=seed, cached=False,
                                 local=False, mixup=False, alpha=0., temperature=4., method=method, low_memory=False)


def one_seed(seed, recipe):
    if recipe == "ex_head":
        for args in (types.SimpleNamespace(arch="ex_head", epochs=300, seed=seed, gce=False),
                     types.SimpleNamespace(arch="ex_head", epochs=200, seed=seed, gce=True)):
            with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"):
                E.run(args)
        return True
    ce = f"p1k_axial_e300_s{seed}"
    gce = f"p1k_axial_e200_s{seed}_from300_gce05"
    for args in (job(ce, 300, seed, "kd"), job(gce, 200, seed, "axial_gce")):
        with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"), \
                S.exclusive_lock(args.name + ".lock"):
            S.run(args)
        if not (S.OUT / args.name / "result.json").exists():
            return False
    return True


def summary():
    rows = []
    for pattern in ("p1k_axial_e200_s*_from300_gce05", "p1k_ex_head_e200_s*_from300_gce05"):
        for f in sorted(S.OUT.glob(pattern + "/result.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            rows.append((r["val_single"], r.get("seed", r["config"]["seed"]), r["best_epoch"], f.parent.name))
    rows.sort(reverse=True)
    print(f"\nПолные циклы 1K (Axial Mirror и ex_head), валидация, моделей: {len(rows)}")
    for v, s, e, n in rows:
        kind = "ex_head" if "ex_head" in n else "axial  "
        mark = "   ← рекорд до прогона" if n == "p1k_axial_e200_s43_from300_gce05" else ""
        print(f"  {kind} сид {s:>3}: вал. {v:.2f}% (эп. GCE {e}){mark}")
    pairs = [(sd, gce_val("ex_head", sd), gce_val("axial", sd)) for sd in range(42, 200)]
    pairs = [(sd, e, a) for sd, e, a in pairs if e is not None and a is not None]
    if pairs:
        print("парные разницы ex_head − Axial Mirror: " + ", ".join(f"сид {sd}: {e - a:+.2f}" for sd, e, a in pairs)
              + f"; среднее {np.mean([e - a for _, e, a in pairs]):+.2f}")
    if rows:
        vals = [r[0] for r in rows]
        print(f"среднее {np.mean(vals):.2f}%, разброс (ст. откл.) {np.std(vals):.2f}, лучший — сид {rows[0][1]} "
              f"({rows[0][0]:.2f}%)")
        (HERE.parent / "queue_logs" / "axial_seeds.json").write_text(json.dumps(
            [dict(seed=s, val=v, best_epoch=e, name=n) for v, s, e, n in rows], indent=1), encoding="utf-8")


RECORD_VAL, RECORD_TEST = 22.80, 23.00


def test_folded(O, folder, r, data, groups):
    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    if (ck["epoch"], ck["val_single"]) != (r["best_epoch"], r["val_single"]) or r["config"]["split_seed"] != 42:
        raise ValueError("checkpoint metadata mismatch")
    S.verify_input_stats(ck, data)
    model = S.build(1000, "axial", groups).to("cuda", memory_format=torch.channels_last)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params != 992 or params != r["params"]:
        raise ValueError("parameter count mismatch")
    if any(not torch.equal(v, groups.cuda()) for k, v in model.named_buffers() if k.split(".")[-1] == "groups"):
        raise ValueError("wrong superclass mapping")
    val, top5 = S.validate(model, data, False, 128)
    if abs(val - r["val_single"]) > .101:
        raise ValueError(f"validation mismatch {val} vs {r['val_single']}")
    score, five = S.validate(model, O.images(vars(S), data), False, 128)
    record = dict(name=folder.name, model="axial (ex_head, свёрнутая)", budget=1000, params=params, seed=r.get("seed", r["config"]["seed"]),
                  checkpoint="best.pt", sha256=S.sha256(folder / "best.pt"), epoch=ck["epoch"],
                  val_single=r["val_single"], val_fp32=val, val_top5_fp32=top5, test_single=score, test_top5=five,
                  correct=round(score * 100), count=10000, test_md5=O.MD5, views=1, tta=False, ensemble=False,
                  device=torch.cuda.get_device_name(), precision="float32",
                  timestamp=datetime.now(S.TZ).isoformat(timespec="seconds"))
    O.save(vars(S), folder / "official_test.json", record)
    print(f"TEST {folder.name} top1={score:.2f} top5={five:.2f}", flush=True)


def finalize():
    logs = HERE.parent / "queue_logs"
    choice_path, final_path = logs / "axial_seeds_choice.json", logs / "axial_seeds_final.json"
    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("official_small.lock"):
        if choice_path.exists():
            choice = json.loads(choice_path.read_text(encoding="utf-8"))
            print(f"решение уже зафиксировано ранее: {choice.get('winner')}")
        else:
            rows = []
            for pattern in ("p1k_axial_e200_s*_from300_gce05", "p1k_ex_head_e200_s*_from300_gce05"):
                for f in S.OUT.glob(pattern + "/result.json"):
                    r = json.loads(f.read_text(encoding="utf-8"))
                    rows.append((r["val_single"], -r.get("seed", r["config"]["seed"]), f.parent.name, r))
            rows.sort(reverse=True)
            winner = None
            if rows and rows[0][0] > RECORD_VAL:
                v, _, name, r = rows[0]
                winner = dict(name=name, seed=r.get("seed", r["config"]["seed"]), val=v, sha256=S.sha256(S.OUT / name / "best.pt"))
            choice = dict(locked=datetime.now(S.TZ).isoformat(timespec="seconds"), rule=f"max val > {RECORD_VAL}",
                          candidates=len(rows), winner=winner)
            choice_path.write_text(json.dumps(choice, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"решение зафиксировано: {winner}")
        winner = choice["winner"]
        if not winner:
            final_path.write_text(json.dumps(dict(status="record_retained", tested=False, choice=choice),
                                             indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"Никто не выше {RECORD_VAL}% на валидации — тест не открывается, итог остаётся сид 43 (23.00%).")
            return
        folder = S.OUT / winner["name"]
        assert S.sha256(folder / "best.pt") == winner["sha256"], "веса изменились после фиксации решения"
        path = folder / "official_test.json"
        if not path.exists():
            check = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py")
            O = importlib.util.module_from_spec(check); check.loader.exec_module(O)
            raw = S.dataset(); data = S.load_data(raw)
            record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            if "ex_head" in folder.name:
                test_folded(O, folder, record, data, raw[-1])
            else:
                O.evaluate(vars(S), folder, record, data, raw[-1], None)
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["sha256"] == winner["sha256"]
        final = dict(status="tested", choice=choice, test_single=result["test_single"], test_top5=result["test_top5"],
                     delta_vs_record_test=round(result["test_single"] - RECORD_TEST, 2))
        final_path.write_text(json.dumps(final, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"ТЕСТ {winner['name']}: {result['test_single']:.2f}% (рекорд 23.00%, разница "
              f"{final['delta_vs_record_test']:+.2f} п.п.); val {winner['val']:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=46)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--min-left", type=int, default=25, help="не начинать сид, если до срока меньше N минут")
    ap.add_argument("--summary", action="store_true", help="только сводка, без теста")
    ap.add_argument("--final", action="store_true", help="сводка + финальный выбор и тест")
    a = ap.parse_args()
    if not (a.summary or a.final):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA недоступна")
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        import os
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        recipe = decide_recipe()
        need = a.min_left if recipe == "axial" else max(a.min_left, 40)
        for seed in range(a.start, a.start + a.count):
            left = (S.TRAIN_STOP - datetime.now(S.TZ)) / timedelta(minutes=1)
            done = gce_val(recipe, seed) is not None
            if done:
                continue
            if left < need:
                print(f"до срока {left:.0f} мин — новый сид не начинаю"); break
            print(f"\n=== {recipe}, сид {seed}, до срока {left / 60:.1f} ч ===", flush=True)
            try:
                if not one_seed(seed, recipe):
                    print("остановлено по сроку"); break
            except SystemExit as e:
                if e.code == 76:
                    print("остановлено по сроку"); break
                raise
    summary()
    if not a.summary:
        finalize()

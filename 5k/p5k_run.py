import argparse, importlib.util, json, random, types
from datetime import datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)
S.PAUSE = HERE / "results" / "_p5k_never_paused"
S.TRAIN_STOP = datetime(2030, 1, 1, tzinfo=S.TZ)
LOGS = HERE.parent / "queue_logs"
RECORD_VAL, RECORD_TEST = 43.26, 42.26


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    torch.cuda.set_rng_state(st["cuda"])


S.restore_rng = restore_rng


def job(name, arch, epochs, seed, method):
    return types.SimpleNamespace(name=name, budget=5000, arch=arch, epochs=epochs, seed=seed, cached=False, local=False,
                                 mixup=False, alpha=0., temperature=4., method=method, low_memory=False)


def run(args, raw, data):
    folder = S.OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        return
    if not (folder / "last.pt").exists() and ((folder / "best.pt").exists() or (folder / "history.csv").exists()):
        raise RuntimeError(f"{folder.name}: нет last.pt, но есть другие файлы — не перезаписываю")

    def say(message):
        line = datetime.now(S.TZ).isoformat(timespec="seconds") + " " + message
        print(line, flush=True)
        with (folder / "log.txt").open("a", encoding="utf-8") as handle:
            print(line, file=handle)

    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("cuda0.large.lock"), S.exclusive_lock(args.name + ".lock"):
        S.train(args, folder, data, None, raw[-1], say)


def val_of(name):
    f = S.OUT / name / "result.json"
    return json.loads(f.read_text(encoding="utf-8"))["val_single"] if f.exists() else None


def finalize(names):
    choice_path, final_path = LOGS / "p5k_choice.json", LOGS / "p5k_final.json"
    with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("official_small.lock"):
        if choice_path.exists():
            choice = json.loads(choice_path.read_text(encoding="utf-8"))
            print("решение уже зафиксировано ранее:", choice["winner"])
        else:
            done = sorted(((val_of(n), n) for n in names if val_of(n) is not None), reverse=True)
            winner = None
            if done and done[0][0] > RECORD_VAL:
                v, n = done[0]
                winner = dict(name=n, val=v, sha256=S.sha256(S.OUT / n / "best.pt"))
            choice = dict(locked=datetime.now(S.TZ).isoformat(timespec="seconds"), rule=f"max val > {RECORD_VAL}",
                          candidates=[dict(name=n, val=v) for v, n in done], winner=winner)
            choice_path.write_text(json.dumps(choice, indent=1, ensure_ascii=False), encoding="utf-8")
            print("решение зафиксировано:", winner)
        winner = choice["winner"]
        if not winner:
            final_path.write_text(json.dumps(dict(status="record_retained", choice=choice), indent=1, ensure_ascii=False),
                                  encoding="utf-8")
            print(f"Никто не выше {RECORD_VAL}% на валидации — тест не открывается, итог 5K остаётся 42.26%.")
            return
        folder = S.OUT / winner["name"]
        assert S.sha256(folder / "best.pt") == winner["sha256"], "веса изменились после фиксации"
        if not (folder / "official_test.json").exists():
            raw = S.dataset(); data = S.load_data(raw)
            record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            O.evaluate(vars(S), folder, record, data, raw[-1], None)
        t = json.loads((folder / "official_test.json").read_text(encoding="utf-8"))
        assert t["sha256"] == winner["sha256"]
        final_path.write_text(json.dumps(dict(status="tested", choice=choice, test_single=t["test_single"],
                                              test_top5=t["test_top5"], delta_vs_record=round(t["test_single"] - RECORD_TEST, 2)),
                                         indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"ТЕСТ {winner['name']}: {t['test_single']:.2f}% (рекорд 5K {RECORD_TEST}%, разница "
              f"{t['test_single'] - RECORD_TEST:+.2f}); val {winner['val']:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=["v2_axgroup_10x12x36_222_base_avg"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--no-test", action="store_true", help="только обучение и сводка, без финального теста")
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    raw = S.dataset(); data = S.load_data(raw)
    record = {42: 43.26, 43: 42.62, 44: 43.18, 45: 42.48}
    finals, summary = [], {}
    for arch in a.arch:
        for seed in a.seeds:
            ce = f"p5k_{arch}_e600_s{seed}"
            gce = f"{ce}_g05e50"
            print(f"\n=== {arch}, сид {seed} ===", flush=True)
            run(job(ce, arch, 600, seed, "kd"), raw, data)
            run(job(gce, arch, 50, seed, "final05"), raw, data)
            finals.append(gce)
            summary.setdefault(arch, []).append((seed, gce))
    for arch, items in summary.items():
        print(f"\nСводка 5K, {arch}, 600 CE + 50 GCE (val; в скобках — рекорд FactorNet того же сида):")
        diffs = []
        for seed, n in items:
            v = val_of(n)
            base = record.get(seed)
            if v is not None and base is not None:
                diffs.append(v - base)
            print(f"  сид {seed}: {v}% ({base}%, {'' if base is None or v is None else f'{v - base:+.2f}'})")
        if diffs:
            print(f"  средняя разница с рекордом по тем же сидам: {np.mean(diffs):+.2f} п.п.")
    if not a.no_test:
        finalize(finals)

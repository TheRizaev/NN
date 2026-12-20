import argparse, importlib.util, json, random, types
from datetime import datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)
S.PAUSE = HERE / "results" / "_p5k_never_paused"
S.TRAIN_STOP = datetime(2030, 1, 1, tzinfo=S.TZ)
LOGS = HERE.parent / "queue_logs"
RECORDS = {
    1000: dict(val={42: 21.66, 43: 22.80, 44: 22.38, 45: 22.14}, best=23.22, test=23.00, arch="axial"),
    5000: dict(val={42: 43.26, 43: 42.62, 44: 43.18, 45: 42.48}, best=43.26, test=42.26,
               arch="v2_axgroup_10x12x36_222_base_avg"),
    10000: dict(val={42: 52.28, 43: 52.60, 44: 52.74}, best=52.74, test=52.11,
                arch="v2_axis_16x25x48_222_base_avg"),
}
BUDGET = 5000
RUN_TAG = "p5k"


def flip_only(x):
    flip = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5
    return torch.where(flip, x.flip(3), x)


def restore_rng(st):
    random.setstate(st["python"])
    engine, keys, pos, gauss, cached = st["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(st["torch"])
    torch.cuda.set_rng_state(st["cuda"])


S.restore_rng = restore_rng


def job(name, arch, epochs, seed, method):
    return types.SimpleNamespace(name=name, budget=BUDGET, arch=arch, epochs=epochs, seed=seed, cached=False, local=False,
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
    RECORD_VAL, RECORD_TEST = RECORDS[BUDGET]["best"], RECORDS[BUDGET]["test"]
    tag = f"p{max(BUDGET // 1000, 1)}k"
    choice_path, final_path = LOGS / f"{RUN_TAG}_choice.json", LOGS / f"{RUN_TAG}_final.json"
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
            print(f"Никто не выше {RECORD_VAL}% на валидации — тест не открывается, итог {tag} остаётся {RECORD_TEST}%.")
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
        print(f"ТЕСТ {winner['name']}: {t['test_single']:.2f}% (рекорд {tag} {RECORD_TEST}%, разница "
              f"{t['test_single'] - RECORD_TEST:+.2f}); val {winner['val']:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, choices=(1000, 5000, 10000), required=True)
    ap.add_argument("--arch", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--no-test", action="store_true", help="только обучение и сводка, без финального теста")
    ap.add_argument("--aug", choices=("weak", "flip"), default="weak",
                    help="weak — как у рекордов (сдвиг до 2 px на батч + отражение); flip — только отражение")
    ap.add_argument("--ce-epochs", type=int, default=600)
    ap.add_argument("--run-tag", default=None,
                    help="своё имя для файлов выбора и теста в queue_logs (новый выбор, если прежний уже зафиксирован)")
    ap.add_argument("--only-final", action="store_true",
                    help="не обучать: сводка по уже готовым прогонам и финальный тест (если обучение прервали)")
    ap.add_argument("--gce", nargs="+", type=int, default=[50, 150],
                    help="длины второго этапа GCE от одного и того же CE-чекпойнта (каждая — отдельный кандидат)")
    a = ap.parse_args()
    BUDGET = a.budget
    a.arch = a.arch or [RECORDS[BUDGET]["arch"]]
    tag = f"p{max(BUDGET // 1000, 1)}k"
    variant = ("_flip" if a.aug == "flip" else "") + (f"_e{a.ce_epochs}" if a.ce_epochs != 600 else "")
    RUN_TAG = a.run_tag or (tag + variant)
    if a.aug == "flip":
        S.shift = flip_only
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    import os
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    raw = S.dataset(); data = S.load_data(raw)
    record = RECORDS[BUDGET]["val"]
    finals, summary = [], {}
    for arch in a.arch:
        for seed in a.seeds:
            ce = f"{tag}_{arch}{'_flip' if a.aug == 'flip' else ''}_e{a.ce_epochs}_s{seed}"
            print(f"\n=== {arch}, сид {seed} ===", flush=True)
            if not a.only_final:
                run(job(ce, arch, a.ce_epochs, seed, "kd"), raw, data)
                (S.OUT / ce / "augmentation.json").write_text(json.dumps(dict(
                    augmentation="flip only, per image" if a.aug == "flip" else "weak: shift<=2px per batch + flip",
                    ce_epochs=a.ce_epochs), ensure_ascii=False), encoding="utf-8")
            gces = []
            for g in a.gce:
                gce = f"{ce}_g05e{g}"
                if not a.only_final:
                    run(job(gce, arch, g, seed, "final05"), raw, data)
                    (S.OUT / gce / "augmentation.json").write_text(json.dumps(dict(
                        augmentation="flip only, per image" if a.aug == "flip" else "weak: shift<=2px per batch + flip"),
                        ensure_ascii=False), encoding="utf-8")
                finals.append(gce)
                gces.append((g, gce))
            if BUDGET == 10000:
                finals.append(ce)
            summary.setdefault(arch, []).append((seed, ce, gces))
    for arch, items in summary.items():
        print(f"\nСводка {RUN_TAG}, {arch}, аугментация {a.aug}, CE {a.ce_epochs} эп. "
              f"(val; в скобках — разница с прежним лучшим на том же сиде):")
        diffs = {}
        for seed, ce, gces in items:
            base = record.get(seed)
            cells = [f"CE {val_of(ce)}"]
            for g, n in gces:
                v = val_of(n)
                if v is not None and base is not None:
                    diffs.setdefault(g, []).append(v - base)
                cells.append(f"GCE{g} {v}" + ("" if v is None or base is None else f" ({v - base:+.2f})"))
            print(f"  сид {seed} (рекорд {base}): " + "; ".join(cells))
        for g, d in diffs.items():
            print(f"  GCE {g} эп.: средняя разница с рекордом {np.mean(d):+.2f} п.п. по {len(d)} сидам")
    if not a.no_test:
        finalize(finals)

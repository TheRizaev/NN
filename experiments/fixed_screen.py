import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--archs", nargs="+", default=["fx8", "fx10", "fx12"])
ap.add_argument("--seeds", nargs="+", type=int, default=[42])
ap.add_argument("--epochs", type=int, default=100)
a = ap.parse_args()

for seed in a.seeds:
    for arch in a.archs:
        code = subprocess.call([sys.executable, "-u", str(HERE / "fixed.py"), "--arch", arch,
                                "--epochs", str(a.epochs), "--seed", str(seed)], cwd=HERE)
        if code:
            sys.exit(f"{arch} сид {seed}: код выхода {code} (75 — видеокарта занята очередью; снимите её с паузы позже)")

print(f"\nСводка, {a.epochs} эпох CE (контроль — Axial Mirror с той же длиной и сидом):")
print(f"{'вариант':8} {'парам.':>6} " + " ".join(f"{'сид ' + str(s):>16}" for s in a.seeds) + f" {'средн. разница':>15}")
for arch in a.archs:
    cells, deltas, params = [], [], "?"
    for seed in a.seeds:
        f = HERE / "results" / f"p1k_{arch}_e{a.epochs}_s{seed}" / "result.json"
        if not f.exists():
            cells.append(f"{'—':>16}"); continue
        r = json.loads(f.read_text(encoding="utf-8"))
        params = r["params"]
        d = r["delta_pp"]
        if d is not None:
            deltas.append(d)
        cells.append(f"{r['val_single']:>6.2f} ({'?' if d is None else f'{d:+.2f}'})".rjust(16))
    mean = f"{sum(deltas) / len(deltas):+.2f}" if deltas else "—"
    print(f"{arch:8} {params:>6} " + " ".join(cells) + f" {mean:>15}")

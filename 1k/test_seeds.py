import importlib.util, json, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)

seeds = [int(a) for a in sys.argv[1:]] or [59, 49, 43]
torch.set_num_threads(2)
raw = data = None
rows = []
with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("official_small.lock"):
    for seed in seeds:
        folder = S.OUT / f"p1k_axial_e200_s{seed}_from300_gce05"
        path = folder / "official_test.json"
        if not path.exists():
            if raw is None:
                raw = S.dataset(); data = S.load_data(raw)
            record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            O.evaluate(vars(S), folder, record, data, raw[-1], None)
        t = json.loads(path.read_text(encoding="utf-8"))
        rows.append((seed, t["val_single"], t["test_single"], t["test_top5"]))
print("\nAxial Mirror, 992 параметра, один проход, fp32:")
print(f"{'сид':>4} {'val, %':>7} {'тест, %':>8} {'top-5, %':>9}")
for seed, v, t, t5 in rows:
    print(f"{seed:>4} {v:>7.2f} {t:>8.2f} {t5:>9.2f}")
print("Итог выбирается по валидации (наибольший val), а не по тесту.")

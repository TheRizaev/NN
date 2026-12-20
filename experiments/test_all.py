import importlib.util, json, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("sunday1", HERE.parent / "core" / "train.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
_o = importlib.util.spec_from_file_location("official_small", HERE.parent / "core" / "official_test.py"); O = importlib.util.module_from_spec(_o); _o.loader.exec_module(O)

patterns = sys.argv[1:] or ["p10k_v2_axis*"]
torch.set_num_threads(2)
raw = S.dataset(); data = S.load_data(raw)
rows = []
with S.exclusive_lock("cuda0.worker.lock"), S.exclusive_lock("official_small.lock"):
    for pattern in patterns:
        for f in sorted(S.OUT.glob(pattern + "/result.json")):
            folder = f.parent
            path = folder / "official_test.json"
            try:
                if not path.exists():
                    O.evaluate(vars(S), folder, json.loads(f.read_text(encoding="utf-8")), data, raw[-1], None)
                t = json.loads(path.read_text(encoding="utf-8"))
                rows.append((t["test_single"], t["val_single"], folder.name))
            except Exception as error:
                print("тест не посчитан:", folder.name, error, flush=True)
rows.sort(reverse=True)
print(f"\nОфициальный тест, моделей: {len(rows)} (сортировка по тесту):")
for t, v, n in rows:
    print(f"  тест {t:6.2f}%  val {v:6.2f}%  {n}")

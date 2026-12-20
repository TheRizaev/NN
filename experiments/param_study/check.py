import argparse
import json

import torch

import common
import models

BUILD = dict(
    p1k=(1_000, lambda: models.AxialMirror(common.superclasses())),
    p5k=(5_000, lambda: models.FactorNet((10, 13, 30), common.superclasses())),
    p10k=(10_000, lambda: models.FactorNet((16, 24, 48), common.superclasses())),
    p50k=(50_000, lambda: models.SepNet(25, 3)),
    p100k=(100_000, lambda: models.SepNet(37, 3)),
    p500k=(500_000, lambda: models.SepNet(91, 3)),
    p1m=(1_000_000, lambda: models.WRN(38, 2)),
)
TOLERANCE = 0.1


def final_result(name):
    results = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(common.result_directory(name).glob("seed*/result.json"))]
    results = [r for r in results if r.get("test_single") is not None]
    chosen = common.ROOT / name / "chosen.json"
    if chosen.exists():
        seed = json.loads(chosen.read_text(encoding="utf-8"))["seed"]
        return next(r for r in results if r["seed"] == seed)
    return max(results, key=lambda r: r["val_single"])


@torch.inference_mode()
def single_view(model, images, labels, ids=None):
    if not images.is_cuda:
        raise RuntimeError("Проверка требует CUDA.")
    model.eval()
    if ids is None:
        ids = torch.arange(len(labels), device=labels.device)
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for part in ids.split(128):
        correct += model(images[part]).argmax(1).eq(labels[part]).sum()
    return round(100 * correct.item() / len(ids), 2)


def check(name, data):
    budget, build = BUILD[name]
    recorded = final_result(name)
    device = data["labels"].device
    saved = torch.load(common.result_directory(name) / f"seed{recorded['seed']}" / "best.pt",
                       map_location=device, weights_only=True)
    model = build().to(device, memory_format=torch.channels_last) if name == "p1k" else build().to(device)
    model.load_state_dict(saved["state_dict"])
    params = common.count_params(model)
    trainable = {key for key, value in model.named_parameters() if value.requires_grad}
    in_file = sum(value.numel() for key, value in saved["state_dict"].items() if key in trainable)
    val = single_view(model, data["images"], data["labels"], data["val"])
    test = single_view(model, data["test_images"], data["test_labels"])
    ok = (params == in_file == recorded["params"] and params <= budget
          and abs(val - recorded["val_single"]) <= TOLERANCE
          and abs(test - recorded["test_single"]) <= TOLERANCE)
    print(f"{budget:9,d}".replace(",", " ") + f" {recorded['seed']:5d} {params:9d} {in_file:9d} "
          f"{val:9.2f} {recorded['val_single']:9.2f} {test:8.2f} {recorded['test_single']:9.2f}   "
          f"{'сходится' if ok else 'НЕ СХОДИТСЯ'}", flush=True)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="лимиты: " + " ".join(BUILD))
    args = parser.parse_args()
    assert all(name in BUILD for name in args.names), f"лимиты: {list(BUILD)}"
    if not torch.cuda.is_available():
        parser.exit(1, "CUDA недоступна. Проверка остановлена.\n")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = common.load_data(device)
    print("    лимит   сид  парам-в  в файле  валидация  записано     тест  записано")
    print("                   сети    весов          %         %        %         %")
    results = [check(name, data) for name in (args.names or list(BUILD))]
    print("Все модели сходятся с записанным." if all(results) else "ЕСТЬ РАСХОЖДЕНИЯ — см. строки выше.")

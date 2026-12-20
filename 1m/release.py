import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from runtime import ROOT, STUDENTS, save, torch
from plot import collect


def publish(result):
    out = STUDENTS / "submission"
    out.mkdir(exist_ok=True)
    chosen = STUDENTS / result["key"]
    ck = torch.load(chosen / "best.pt", weights_only=True, map_location="cpu")
    cfg = ck["config"]
    save(out / "best.pt", dict(state_dict=ck["state_dict"], arch=cfg["arch"], spec=cfg["spec"],
                               mean=cfg["mean"], std=cfg["std"]))
    for source in (STUDENTS / "families.py", STUDENTS / "dense.py", ROOT / "param_study/models.py"):
        shutil.copyfile(source, out / source.name)
    inference = '''
from pathlib import Path
import torch
from families import make


def load():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    checkpoint = torch.load(Path(__file__).with_name("best.pt"), map_location="cuda", weights_only=True)
    model = make(checkpoint["arch"], checkpoint["spec"]).to(device="cuda", memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["state_dict"])
    mean, std = [torch.tensor(checkpoint[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]

    @torch.inference_mode()
    def predict(image):
        if image.shape != (3, 32, 32) or image.dtype != torch.uint8:
            raise ValueError("Expected one RGB image, uint8 CHW 32x32")
        x = image.cuda().float().unsqueeze(0).div_(255).sub_(mean).div_(std)
        with torch.autocast("cuda"):
            return model(x.contiguous(memory_format=torch.channels_last))[0]
    return predict
'''
    (out / "inference.py").write_text(inference.lstrip(), encoding="utf-8")
    old = collect()
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.semilogx([r["params"] for r in old], [r["test"] for r in old], "o-", label="Прежние результаты")
    ax.scatter(result["params"], result["test_top1"], s=65, marker="D", label="Новый ученик")
    ax.annotate(f"{result['test_top1']:.2f}%", (result["params"], result["test_top1"]),
                xytext=(-5, 9), textcoords="offset points", ha="right")
    ax.set(xlabel="Обучаемые параметры", ylabel="Тест CIFAR-100, Top-1 (%)", ylim=(0, 100))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(out / "curve.png", dpi=160)
    plt.close(fig)
    text = (f"# CIFAR-100 · {cfg['arch']}\n\n"
            f"Одна сеть, {result['params']:,} обучаемых параметров. Валидация {result['val_top1']:.2f}%, "
            f"официальный тест Top-1 {result['test_top1']:.2f}% и Top-5 {result['test_top5']:.2f}%. "
            f"Предыдущий результат на тесте 76.85%.\n\n"
            f"Ученик обучен с нуля на 45 000 изображениях. Единственный учитель {cfg['teacher']} "
            f"использует внешнее предобучение Meta DINOv2 на LVD-142M. "
            f"Эпоха и рецепт выбраны по 5 000 валидационным изображениям.\n\n"
            "В inference.py функция load() возвращает классификатор одного RGB-изображения "
            "uint8 формы (3, 32, 32) на NVIDIA CUDA. Выход содержит 100 логитов в порядке CIFAR-100.\n")
    (out / "README.md").write_text(text, encoding="utf-8")
    save(out / "result.json", result)

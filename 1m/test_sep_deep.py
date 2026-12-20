import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "teachers"))
sys.path.insert(0, str(HERE))
from runtime import common, cuda, data, digest, save, torch
from families import make

RESULT = HERE / "test_sep_deep.json"
CHOICE = HERE / "selection_sep_deep.json"


@torch.inference_mode()
def accuracy(net, pixels, labels, mean, std, batch=500):
    hits = torch.zeros(2, dtype=torch.long, device="cuda")
    for i in range(0, len(pixels), batch):
        x = pixels[i:i + batch].cuda().float().div_(255).sub_(mean).div_(std)
        logits = net(x.contiguous(memory_format=torch.channels_last)).float()
        if not logits.isfinite().all():
            raise FloatingPointError("нечисловые логиты")
        y = labels[i:i + batch].cuda()
        top = logits.topk(5, dim=1).indices.eq(y[:, None])
        hits += torch.stack((top[:, 0].sum(), top.any(1).sum()))
    return [round(100 * h / len(pixels), 2) for h in hits.tolist()]


def main():
    if RESULT.exists():
        r = json.loads(RESULT.read_text(encoding="utf-8"))
        print(f"Тест уже посчитан ранее: top-1 {r['test_top1']}%, top-5 {r['test_top5']}% ({r['key']})")
        return
    cuda()
    winner = json.loads((HERE / "comparison" / "winner.json").read_text(encoding="utf-8"))
    cfg, key = winner["config"], winner["key"]
    path = HERE / key / "best.pt"
    net = make(cfg["arch"], cfg["spec"]).to("cuda", memory_format=torch.channels_last).eval()
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net.load_state_dict(ck["state_dict"], strict=True)
    params = common.count_params(net)
    assert params == sum(p.numel() for p in net.parameters()) <= 1_000_000, params
    mean, std = [torch.tensor(cfg[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]

    pixels, labels, _, val = data()
    val_top1, val_top5 = accuracy(net, pixels[val], labels[val], mean, std)
    print(f"{key}: {cfg['arch']} {cfg['spec']}, {params} параметров, учитель {cfg['teacher']}")
    print(f"валидация сейчас {val_top1}% (записано {winner['val_top1']}%)")
    if abs(val_top1 - winner["val_top1"]) > 0.15:
        raise SystemExit("валидация не совпадает с записанной — тест не открываю")

    choice = dict(key=key, sha256=digest(path), val_top1=winner["val_top1"], params=params,
                  locked=datetime.now().isoformat(timespec="seconds"),
                  reason="кандидат 1M с лучшей валидацией (78.36% > 77.74% у текущего итога WRN-38)")
    if CHOICE.exists() and json.loads(CHOICE.read_text(encoding="utf-8"))["sha256"] != choice["sha256"]:
        raise SystemExit("выбор уже зафиксирован для других весов")
    save(CHOICE, choice)

    test_pixels, test_labels, _ = common._read("test")
    assert len(test_pixels) == 10000
    top1, top5 = accuracy(net, torch.from_numpy(test_pixels), torch.from_numpy(test_labels), mean, std)
    save(RESULT, dict(**choice, arch=cfg["arch"], spec=cfg["spec"], teacher=cfg["teacher"], val_check=val_top1,
                      test_top1=top1, test_top5=top5, views=1, tta=False, ensemble=False, precision="float32",
                      device=torch.cuda.get_device_name(), tested=datetime.now().isoformat(timespec="seconds")))
    print(f"ТЕСТ SepNet(96,5) 1M: top-1 {top1}%, top-5 {top5}% (текущий итог 1M — 76.85%, разница {top1 - 76.85:+.2f})")


if __name__ == "__main__":
    main()

import argparse, json, os, sys, time
import numpy as np, torch
from fm_common import HERE, ROOT, load_project_data, dataset_digest, make_table, table_slice, render, evaluate

sys.path.insert(0, str(ROOT / "experiments" / "teachers"))
import runtime
from probe import head

p = argparse.ArgumentParser()
p.add_argument("--teacher", default="dinov2_vitl14")
p.add_argument("--rounds", type=int, default=48)
p.add_argument("--seed_base", type=int, default=7_000_000)
p.add_argument("--out", default=str(HERE / "cache"))
args = p.parse_args()

dev = runtime.cuda()
out = os.path.abspath(args.out); rdir = os.path.join(out, "rounds"); os.makedirs(rdir, exist_ok=True)
tdir = runtime.HERE / args.teacher
selected = json.loads((tdir / "selected.json").read_text())
bench = json.loads((tdir / "benchmark.json").read_text())
feat_meta = json.loads((tdir / "features.json").read_text())
cfg = selected["config"]
head_path = tdir / selected["key"] / "best.pt"
assert runtime.digest(head_path) == selected["head_sha256"], "голова учителя не совпадает с selected.json"
if runtime.digest(runtime.HERE / f"{args.teacher}_pretrain.pth") != feat_meta["weights_sha256"]:
    raise ValueError("веса DINOv2 отличаются от тех, на которых обучали голову")

pixels, labels, _, _, train, val = load_project_data()
digest = dataset_digest()
assert digest == feat_meta["dataset_sha256"], "другой файл CIFAR-100"
Xtr = torch.from_numpy(pixels[train]).to(dev)
Xva, Yva = torch.from_numpy(pixels[val]).to(dev), torch.from_numpy(labels[val]).to(dev)

with runtime.lock(__import__("pathlib").Path(out)):
    net = runtime.backbone(args.teacher)
    classifier = head(cfg["input_dim"], cfg["mlp"]).to(dev).eval()
    classifier.load_state_dict(torch.load(head_path, map_location="cpu", weights_only=True)["state_dict"])

    @torch.inference_mode()
    def teacher(x01):
        feat = runtime.features(net, x01 * 255)
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            return classifier(runtime.represent(feat, cfg["kind"]).float()).float()

    bs = bench["batch"]
    acc = evaluate(teacher, Xva, Yva, bs=bs)
    print(f"учитель {args.teacher}: вал. {acc * 100:.2f}% (в selected.json {selected['val_top1']}%)", flush=True)
    if acc * 100 < selected["val_top1"] - 1.0:
        raise RuntimeError("точность учителя заметно ниже ожидаемой — путь подготовки картинок не совпадает")

    meta = dict(teacher=args.teacher, head_sha256=selected["head_sha256"], teacher_val=acc,
                dataset_sha256=digest, train_ids=train.tolist(), seed_base=args.seed_base,
                augment="affine crop s∈[0.6,1] + flip, mixup 0.4 / cutmix 0.4 / none 0.2 (fm_common.make_table)")
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path):
        old = json.load(open(meta_path))
        assert old["train_ids"] == meta["train_ids"] and old["seed_base"] == args.seed_base, "кэш от другого сплита/seed"
    meta["rounds"] = args.rounds
    json.dump(meta, open(meta_path, "w"))

    t_start, done = time.time(), 0
    for r in range(args.rounds):
        path = os.path.join(rdir, f"round_{r:04d}.pt")
        if os.path.exists(path):
            continue
        tab = make_table(len(Xtr), seed=args.seed_base + r)
        logits = torch.empty(len(Xtr), 100, dtype=torch.float16)
        for i in range(0, len(Xtr), bs):
            tb = table_slice(tab, slice(i, i + bs))
            y = teacher(render(Xtr, tb, dev))
            if not y.isfinite().all():
                raise FloatingPointError("нечисловые логиты учителя")
            logits[i:i + bs] = y.half().cpu()
        torch.save({"table": tab, "logits": logits, "round": r, "seed": args.seed_base + r}, path + ".tmp")
        os.replace(path + ".tmp", path)
        done += 1
        per = (time.time() - t_start) / done
        left = sum(not os.path.exists(os.path.join(rdir, f"round_{k:04d}.pt")) for k in range(args.rounds))
        print(f"{time.strftime('%H:%M:%S')} раунд {r + 1}/{args.rounds}: {per / 60:.1f} мин/раунд, "
              f"осталось ~{left * per / 3600:.1f} ч", flush=True)
print("Кэш готов:", rdir)

import argparse, copy, glob, json, math, os, time, numpy as np, torch, torch.nn.functional as F
from fm_common import *

p = argparse.ArgumentParser()
p.add_argument("--arch", choices=sorted(ARCHS), default="sep_deep")
p.add_argument("--cache_dir", default=str(HERE / "cache"))
p.add_argument("--out_dir", default=str(HERE / "runs"))
p.add_argument("--tag", default=None, help="имя папки запуска (по умолчанию <arch>_e<epochs>)")
p.add_argument("--epochs", type=int, default=800)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=None, help="по умолчанию 0.05 для sep_deep, 0.1 для wrn38/wrn22")
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--T", type=float, default=1.0)
p.add_argument("--ema", type=float, default=0.9995)
p.add_argument("--eval_every", type=int, default=10)
p.add_argument("--save_every", type=int, default=1, help="как часто сохранять состояние для продолжения (эпох)")
p.add_argument("--extend_from", default=None,
               help="папка законченного запуска: взять его веса и дообучить ещё --epochs эпох с новым cosine")
p.add_argument("--force_resume", action="store_true", help="продолжить, даже если параметры отличаются от сохранённых")
p.add_argument("--max_rounds", type=int, default=0, help="0 = все найденные раунды")
p.add_argument("--compile", action="store_true")
p.add_argument("--eval_test", action="store_true")
p.add_argument("--max_steps", type=int, default=0, help="только для проверки кода")
args = p.parse_args()
parent = None
if args.extend_from:
    parent = json.load(open(os.path.join(args.extend_from, "config.json")))
    assert parent["arch"] == args.arch, "продолжать можно только ту же архитектуру"
base_lr = {"sep_deep": 0.05, "wrn38": 0.1, "wrn22": 0.1}[args.arch]
args.lr = args.lr or (base_lr / 2 if parent else base_lr)
if parent:
    args.warmup = min(args.warmup, 2)
    args.tag = args.tag or f"{os.path.basename(os.path.normpath(args.extend_from))}+{args.epochs}"
else:
    args.tag = args.tag or f"{args.arch}_e{args.epochs}"
round_offset = parent["round_offset"] + parent["epochs"] if parent else 0
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
torch.backends.cudnn.benchmark = True
run_dir = os.path.join(args.out_dir, args.tag); os.makedirs(run_dir, exist_ok=True)
best_path, last_path = os.path.join(run_dir, "student_best.pt"), os.path.join(run_dir, "student_last.pt")

pixels, labels, test_pixels, test_labels, tr_idx, va_idx = load_project_data()
Xtr = torch.from_numpy(pixels[tr_idx]).to(dev)
Xva, Yva = torch.from_numpy(pixels[va_idx]).to(dev), torch.from_numpy(labels[va_idx]).to(dev)
m_ = pixels[tr_idx].astype(np.float64) / 255
mean = torch.tensor(m_.mean((0, 2, 3)), dtype=torch.float32, device=dev).view(1, 3, 1, 1)
std = torch.tensor(m_.std((0, 2, 3)), dtype=torch.float32, device=dev).view(1, 3, 1, 1)
del m_

model, n_params = build_student(args.arch)
model = model.to(dev).to(memory_format=torch.channels_last)
STUDENT_CFG = {"arch": args.arch}
print(f"ученик {args.arch}: {n_params} обучаемых параметров (лимит {PARAM_LIMIT}), lr {args.lr}, bs {args.bs}")
ema = copy.deepcopy(model).eval()
for q in ema.parameters():
    q.requires_grad_(False)

def run(net, x):
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        return net(x).float()

if args.eval_test:
    import hashlib
    sha = hashlib.sha256(open(best_path, "rb").read()).hexdigest()
    print(f"открываю тест для {best_path}\nSHA-256 весов: {sha}")
    ck = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    Xte, Yte = torch.from_numpy(test_pixels).to(dev), torch.from_numpy(test_labels).to(dev)
    acc = evaluate(lambda x: run(model, x), Xte, Yte)
    print(f"ТЕСТ (один прогон): {acc:.4f}; выбран по val {ck['val_acc']:.4f} (эпоха {ck['epoch']}, {ck['which']})")
    json.dump({"test_acc": acc, "weights_sha256": sha, "arch": args.arch, **{k: ck[k] for k in ("val_acc", "epoch", "which", "params")}},
              open(os.path.join(run_dir, "test_result.json"), "w"))
    raise SystemExit

meta = json.load(open(os.path.join(args.cache_dir, "meta.json")))
assert meta["train_ids"] == tr_idx.tolist(), "кэш построен на другом сплите"
assert meta["dataset_sha256"] == dataset_digest(), "кэш построен на другом файле CIFAR-100"
print(f"учитель кэша: {meta['teacher']}, вал. {meta['teacher_val'] * 100:.2f}%")
files = sorted(glob.glob(os.path.join(args.cache_dir, "rounds", "round_*.pt")))
planned = meta.get("rounds")
if planned and len(files) < planned and not args.max_rounds:
    raise SystemExit(f"Кэш ещё не готов: {len(files)} из {planned} раундов. Дождитесь cache_teacher.py "
                     f"или явно задайте --max_rounds {len(files)}.")
if args.max_rounds:
    files = files[:args.max_rounds]
assert files, "не найден кэш учителя (rounds/round_*.pt)"
rounds = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
print(f"раундов в кэше: {len(rounds)}; каждый раунд будет повторён ~{args.epochs / len(rounds):.1f} раз")

decay = [q for n_, q in model.named_parameters() if q.ndim > 1]
no_decay = [q for n_, q in model.named_parameters() if q.ndim <= 1]
opt = torch.optim.SGD([{"params": decay, "weight_decay": args.wd},
                       {"params": no_decay, "weight_decay": 0.0}],
                      lr=args.lr, momentum=0.9, nesterov=True)
steps_per_epoch = len(Xtr) // args.bs
total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
train_net = torch.compile(model) if args.compile else model

config = {k: getattr(args, k) for k in ("arch", "epochs", "bs", "lr", "wd", "warmup", "T", "ema", "max_rounds")}
config.update(params=n_params, rounds=len(rounds), round_offset=round_offset,
              extend_from=os.path.abspath(args.extend_from) if args.extend_from else None,
              teacher=meta["teacher"], teacher_val=meta["teacher_val"])
config_path = os.path.join(run_dir, "config.json")
if os.path.exists(config_path):
    saved = json.load(open(config_path))
    diff = {k: (saved.get(k), v) for k, v in config.items() if saved.get(k) != v}
    if diff and not args.force_resume:
        raise SystemExit(f"Параметры отличаются от сохранённых в {config_path} (было, стало): {diff}\n"
                         f"Запустите с теми же параметрами, другим --tag или с --force_resume.")
else:
    json.dump(config, open(config_path, "w"), indent=1)

start_ep, best, log = 0, {"val_acc": 0.0}, []
if os.path.exists(last_path):
    ck = torch.load(last_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    start_ep, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
    torch.set_rng_state(ck["rng_cpu"])
    if dev == "cuda" and ck.get("rng_cuda") is not None:
        torch.cuda.set_rng_state(ck["rng_cuda"])
    print(f"продолжаю с эпохи {start_ep} из {args.epochs}, лучший val пока {best['val_acc']:.4f}")
elif parent:
    ck = torch.load(os.path.join(args.extend_from, "student_last.pt"), map_location=dev, weights_only=False)
    assert ck["epoch"] == parent["epochs"] - 1, "исходный запуск ещё не закончен — сначала доучите его"
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
    print(f"дообучение от {args.extend_from} (эпох там: {parent['epochs']}, лучший val {ck['best']['val_acc']:.4f}); "
          f"новый cosine на {args.epochs} эп., пиковый lr {args.lr}")

def save_best(net, which, acc, ep):
    global best
    best = {"val_acc": acc, "epoch": ep, "which": which}
    torch.save({"model": net.state_dict(), "cfg": STUDENT_CFG, "params": n_params,
                "mean": mean.cpu(), "std": std.cpu(), **best}, best_path)

step = 0
for ep in range(start_ep, args.epochs):
    model.train(); t0 = time.time()
    rd = rounds[(round_offset + ep) % len(rounds)]
    order = torch.randperm(len(Xtr)).numpy()
    for i in range(steps_per_epoch):
        sel = order[i * args.bs:(i + 1) * args.bs]
        tb = table_slice(rd["table"], sel)
        t_logits = rd["logits"][sel].to(dev, non_blocking=True).float()
        x = render(Xtr, tb, dev)
        s_logits = run(train_net, x)
        loss = F.kl_div(F.log_softmax(s_logits / args.T, 1), F.softmax(t_logits / args.T, 1),
                        reduction="batchmean") * args.T ** 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        ema_update(ema, model, args.ema)
        step += 1
        if args.max_steps and step >= args.max_steps:
            break
    rec = {"epoch": ep, "loss": loss.item(), "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
    last_epochs = ep >= args.epochs - 20
    if (ep + 1) % args.eval_every == 0 or last_epochs or (args.max_steps and step >= args.max_steps):
        model.eval()
        a_raw = evaluate(lambda x: run(model, x), Xva, Yva)
        a_ema = evaluate(lambda x: run(ema, x), Xva, Yva)
        rec.update(val_raw=a_raw, val_ema=a_ema)
        if a_raw > best["val_acc"]:
            save_best(model, "raw", a_raw, ep)
        if a_ema > best["val_acc"]:
            save_best(ema, "ema", a_ema, ep)
        print(f"ep {ep}: loss {rec['loss']:.4f} val raw {a_raw:.4f} ema {a_ema:.4f} "
              f"(best {best['val_acc']:.4f}) {rec['sec']:.1f}s/эп", flush=True)
    log.append(rec)
    if (ep + 1) % args.save_every == 0 or ep == args.epochs - 1 or args.max_steps:
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                    "epoch": ep, "best": best, "log": log}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
    if args.max_steps and step >= args.max_steps:
        break

json.dump({"best": best, "params": n_params, "cfg": STUDENT_CFG, "config": config, "log": log},
          open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
print("Готово. Лучший val:", best)

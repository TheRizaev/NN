import math, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "param_study"))
import common as project
import models

PARAM_LIMIT = 1_000_000
ARCHS = {
    "sep_deep": lambda: models.SepNet(96, 5),
    "wrn38": lambda: models.WRN(38, 2),
    "wrn22": lambda: models.WRN(30, 3),
}

def build_student(arch):
    model = ARCHS[arch]()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < n <= PARAM_LIMIT, f"{arch}: {n} обучаемых параметров > {PARAM_LIMIT}"
    return model, n

def load_project_data():
    pixels, labels, _ = project._read("train")
    test_pixels, test_labels, _ = project._read("test")
    train, val = project.split_indices(labels, seed=42)
    assert (len(train), len(val), len(set(train) | set(val))) == (45000, 5000, 50000)
    return pixels, labels, test_pixels, test_labels, np.asarray(train), np.asarray(val)

def dataset_digest():
    import hashlib
    h = hashlib.sha256()
    with (project.DATA / "train").open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()

def ema_update(ema, model, decay):
    with torch.no_grad():
        for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(m.detach(), alpha=1 - decay)
            else:
                e.copy_(m)

@torch.no_grad()
def evaluate(fn, images_u8, labels_t, bs=1000):
    correct = 0
    for i in range(0, len(images_u8), bs):
        x = images_u8[i:i + bs].float() / 255
        correct += (fn(x).argmax(1) == labels_t[i:i + bs]).sum().item()
    return correct / len(images_u8)

def _geo(rng, n, smin=0.6, extra_shift=0.25):
    s = rng.uniform(smin, 1.0, n)
    a = np.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3), n) / 2)
    sx, sy = np.minimum(s * a, 1.0), np.minimum(s / a, 1.0)
    tx = rng.uniform(-1, 1, n) * (1 - sx + extra_shift)
    ty = rng.uniform(-1, 1, n) * (1 - sy + extra_shift)
    flip = np.where(rng.rand(n) < 0.5, -1.0, 1.0)
    return np.stack([sx * flip, sy, tx, ty], 1).astype(np.float32)

def make_table(n_train, seed, p_mix=(0.2, 0.4, 0.4)):
    rng = np.random.RandomState(seed)
    n = n_train
    a = rng.permutation(n).astype(np.int64)
    b = rng.randint(0, n, n).astype(np.int64)
    mode = rng.choice(3, n, p=p_mix).astype(np.int64)
    lam = rng.uniform(0, 1, n).astype(np.float32)
    lam[mode == 0] = 1.0
    cut = np.sqrt(1 - lam)
    w = np.round(32 * cut).astype(np.int64)
    cx, cy = rng.randint(0, 32, n), rng.randint(0, 32, n)
    x0, y0 = np.clip(cx - w // 2, 0, 32), np.clip(cy - w // 2, 0, 32)
    x1, y1 = np.clip(cx + (w + 1) // 2, 0, 32), np.clip(cy + (w + 1) // 2, 0, 32)
    box = np.stack([x0, y0, x1, y1], 1).astype(np.int64)
    lam_cm = 1 - (x1 - x0) * (y1 - y0) / 1024.0
    lam = np.where(mode == 2, lam_cm, lam).astype(np.float32)
    return dict(a=a.astype(np.int32), b=b.astype(np.int32), geo_a=_geo(rng, n), geo_b=_geo(rng, n),
                mode=mode.astype(np.int8), lam=lam, box=box.astype(np.uint8))

def table_slice(t, sl):
    return {k: v[sl] for k, v in t.items()}

def _warp(x, geo):
    B = x.shape[0]
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 1, 1] = geo[:, 0], geo[:, 1]
    theta[:, 0, 2], theta[:, 1, 2] = geo[:, 2], geo[:, 3]
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

@torch.no_grad()
def render(images_u8, tb, device):
    g = lambda k: torch.as_tensor(tb[k], device=device)
    xa = _warp(images_u8[g("a").long()].float() / 255, g("geo_a"))
    xb = _warp(images_u8[g("b").long()].float() / 255, g("geo_b"))
    mode, lam = g("mode").long(), g("lam").view(-1, 1, 1, 1)
    out = xa.clone()
    m1 = mode == 1
    out[m1] = lam[m1] * xa[m1] + (1 - lam[m1]) * xb[m1]
    m2 = (mode == 2).nonzero().flatten()
    if len(m2):
        box = g("box").long()[m2]
        yy = torch.arange(32, device=device).view(1, 32, 1)
        xx = torch.arange(32, device=device).view(1, 1, 32)
        mask = ((xx >= box[:, 0, None, None]) & (xx < box[:, 2, None, None]) &
                (yy >= box[:, 1, None, None]) & (yy < box[:, 3, None, None])).unsqueeze(1)
        out[m2] = torch.where(mask, xb[m2], xa[m2])
    return out.clamp_(0, 1)

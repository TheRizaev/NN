import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def views(pixels, coordinates):
    n = len(pixels)
    top, left, flip = coordinates.long().unbind(1)
    steps = torch.arange(32, device=pixels.device)
    y = top[:, None] + steps - 4
    x = left[:, None] + torch.where(flip[:, None].bool(), 31 - steps, steps) - 4
    y = 31 - (31 - y.abs()).abs()
    x = 31 - (31 - x.abs()).abs()
    return pixels.permute(0, 2, 3, 1)[torch.arange(n, device=x.device)[:, None, None],
                                      y[:, :, None], x[:, None, :]].permute(0, 3, 1, 2)


class DinoCache:
    def __init__(self, cifar_dir, cache_dir=None):
        folder = Path(cache_dir) if cache_dir is not None else ROOT / "cache"
        cifar = Path(cifar_dir)
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        cfg = json.loads((ROOT / "transfer.json").read_text(encoding="utf-8"))
        if sha256(cifar / "train") != self.manifest["dataset_sha256"] or sha256(cifar / "meta") != cfg["meta_sha256"]:
            raise ValueError("CIFAR-100 train/meta differs from the source dataset")
        with (cifar / "meta").open("rb") as f:
            self.classes = [s.decode() for s in pickle.load(f, encoding="bytes")[b"fine_label_names"]]
        if self.classes != self.manifest["classes"]:
            raise ValueError("CIFAR-100 class order mismatch")
        with (cifar / "train").open("rb") as f:
            dataset = pickle.load(f, encoding="bytes")
        self.pixels = torch.from_numpy(dataset[b"data"].reshape(50000, 3, 32, 32))
        self.labels = torch.tensor(dataset[b"fine_labels"], dtype=torch.long)
        self.train_ids = torch.load(folder / "train_ids.pt", weights_only=True, map_location="cpu")
        rng = np.random.default_rng(self.manifest["split_seed"])
        tr, va = [], []
        for label in range(100):
            order = rng.permutation(np.flatnonzero(self.labels.numpy() == label))
            tr.extend(order[50:])
            va.extend(order[:50])
        if not torch.equal(self.train_ids, torch.tensor(tr)):
            raise ValueError("Training split mismatch")
        self.val_ids = torch.tensor(va)
        self._row = torch.full((50000,), -1, dtype=torch.long)
        self._row[self.train_ids] = torch.arange(45000)
        self.mean = torch.tensor(cfg["student_mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["student_std"]).view(1, 3, 1, 1)
        self.num_views = self.manifest["count"]
        if (self.num_views, self.manifest["shard_size"]) != (32, 3000):
            raise ValueError("Unexpected cache format")
        self.logits = torch.empty((32, 45000, 100), dtype=torch.float16)
        self.coords = torch.empty((32, 45000, 3), dtype=torch.uint8)
        for view in range(self.num_views):
            for start in range(0, 45000, 3000):
                path = folder / f"view{view:02d}_{start:05d}.pt"
                item = torch.load(path, weights_only=True, map_location="cpu")
                part = slice(start, start + 3000)
                coords, logits = item["coords"], item["logits"]
                if (not torch.equal(self.train_ids[part], item["ids"]) or
                        logits.dtype != torch.float16 or logits.shape != (3000, 100) or
                        coords.dtype != torch.uint8 or coords.shape != (3000, 3)):
                    raise ValueError(f"Invalid shard: {path.name}")
                self.logits[view, part] = logits
                self.coords[view, part] = coords

    def batch(self, image_ids, view_ids=None, device="cuda"):
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA is required for distillation")
        ids = torch.as_tensor(image_ids, device="cpu")
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or not len(ids):
            raise ValueError("Expected a nonempty vector of integer original image IDs")
        if ids.min() < 0 or ids.max() >= len(self._row):
            raise IndexError("CIFAR ID out of range")
        rows = self._row[ids]
        if rows.min() < 0:
            raise ValueError("A validation ID has no training logits")
        if view_ids is None:
            view = torch.randint(self.num_views, (len(ids),))
        else:
            view = torch.as_tensor(view_ids, device="cpu")
            if view.ndim == 0:
                view = view.expand(len(ids))
            if view.shape != ids.shape or view.dtype not in (torch.int32, torch.int64) or view.min()<0 or view.max()>=self.num_views:
                raise ValueError("Expected one view in [0,31] per image")
        x = views(self.pixels[ids].to(dev), self.coords[view, rows].to(dev))
        x = x.float().div_(255).sub_(self.mean.to(dev)).div_(self.std.to(dev))
        return x.contiguous(memory_format=torch.channels_last), self.labels[ids].to(dev), self.logits[view, rows].to(dev)


def kd_loss(student_logits, labels, teacher_logits, alpha=0.7, temperature=4.0):
    if not student_logits.is_cuda or labels.device != student_logits.device or teacher_logits.device != student_logits.device:
        raise ValueError("Student, labels and teacher logits must be on the same CUDA device")
    if student_logits.shape != teacher_logits.shape or student_logits.shape != (labels.numel(), 100):
        raise ValueError("Expected aligned [N,100] logits")
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError("Invalid KD settings")
    s, t = student_logits.float(), teacher_logits.detach().float()
    ce = F.cross_entropy(s, labels)
    kl = F.kl_div(F.log_softmax(s / temperature, dim=1), F.softmax(t / temperature, dim=1), reduction="batchmean")
    return (1-alpha)*ce + alpha*temperature**2*kl

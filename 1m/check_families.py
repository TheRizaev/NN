import json
import statistics
import sys
import time
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "teachers"))
from runtime import common, cuda, save, torch
from families import make
from gpu_bench import cap, telemetry


def count(arch, spec):
    with torch.device("meta"):
        return common.count_params(make(arch, spec))


def widest(arch, specs):
    valid = [s for s in specs if count(arch, s) <= 1_000_000]
    return max(valid, key=lambda s: count(arch, s))


def check(arch, spec, batch=16):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    model = make(arch, spec).to("cuda", memory_format=torch.channels_last)
    n = common.count_params(model)
    assert n == count(arch, spec) == sum(p.numel() for p in model.parameters()) <= 1_000_000
    x = torch.randn(batch, 3, 32, 32, device="cuda").contiguous(memory_format=torch.channels_last)
    y = torch.arange(batch, device="cuda") % 100
    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    durations = []
    for step in range(9):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            output = model(x)
            loss = torch.nn.functional.cross_entropy(output, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if step == 0:
            assert output.shape == (batch, 100) and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
            before = next(model.parameters()).detach().clone()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        if step >= 3:
            durations.append(time.perf_counter()-start)
        if step == 0:
            assert not torch.equal(before, next(model.parameters()))
    with torch.inference_mode(), torch.autocast("cuda"):
        out = model.eval()(x[:1])
        assert out.shape == (1, 100) and out.isfinite().all()
    return dict(spec=spec, params=n, training_images_per_second=batch/statistics.median(durations),
                peak_mib=torch.cuda.max_memory_allocated()/2**20, batch=batch,
                free_mib=telemetry()["memory.free"], cuda_forward_backward=True)


def main():
    cuda()
    cap(1.6)
    configs = {"sep131": [{"width":131,"depth":3}], "wrn38": [{}],
               "dense24": [widest("dense24", [dict(growth=g, depth=d) for d in range(3,25)]) for g in (16, 20, 24, 28, 32)],
               "inverted": [widest("inverted", [dict(width=w) for w in range(8,97,8)])],
               "resnext": [widest("resnext", [dict(width=w) for w in range(16,161,16)])],
               "sep_deep": [widest("sep_deep", [dict(depth=d, width=w) for w in range(8,137,4)]) for d in (5,6,7)]}
    chosen, trials = {}, {}
    for arch, candidates in configs.items():
        trials[arch] = [check(arch, spec) for spec in candidates]
        eligible = [row for row in trials[arch] if row["params"] >= 0.90*max(r["params"] for r in trials[arch])]
        chosen[arch] = max(eligible, key=lambda r:r["training_images_per_second"])
        print(arch, chosen[arch], flush=True)
    save(P / "hardware" / "architectures.json", dict(chosen=chosen, candidates=trials))


if __name__ == "__main__":
    main()

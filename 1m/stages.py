import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from itertools import combinations
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "teachers"))
from runtime import CACHE, cuda, log, save, torch
from gpu_bench import cap, telemetry
from fit import fit

ARCHES = ("sep131", "wrn38", "dense24", "inverted", "resnext", "sep_deep")
ROOT = P / "comparison"
HARDWARE = P / "hardware"
GIB = 1024


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def launch(script, args, logfile):
    with logfile.open("a", encoding="utf-8") as out:
        return subprocess.Popen([sys.executable, "-u", str(P / script), *map(str,args)], stdout=out, stderr=subprocess.STDOUT)


def bench_group(arches, batch, limits, *, real=True):
    folder = HARDWARE / ("cal_" + uuid.uuid4().hex[:10])
    folder.mkdir(parents=True)
    signal = folder / "start"
    jobs = []
    try:
        for arch in arches:
            path = folder / (arch + ".json")
            args = ["--arch", arch, "--batch", batch, "--gib", limits[arch], "--seconds", 20,
                    "--output", path, "--barrier", signal]
            if real:
                args.append("--real")
            jobs.append(launch("gpu_bench.py", args, folder / (arch + ".log")))
        deadline = time.monotonic()+170
        while not all((folder/(a+".ready")).exists() for a in arches):
            if any(p.poll() is not None for p in jobs) or time.monotonic()>deadline:
                return None
            time.sleep(.3)
        signal.touch()
        codes = [p.wait() for p in jobs]
        if any(codes):
            return None
        return {a:read(folder/(a+".json")) for a in arches}
    finally:
        signal.with_suffix(".abort").touch()
        for p in jobs:
            p.wait()


def calibrate():
    path = HARDWARE / "student_capacity.json"
    if path.exists():
        return read(path)
    budget = (telemetry()["memory.free"]-2048)/GIB
    for batch in (128,64,32,16):
        solo = {}
        for a in ARCHES:
            result = bench_group([a], batch, {a:budget})
            if not result:
                break
            solo[a] = result[a]
        if len(solo) == len(ARCHES):
            break
    else:
        raise RuntimeError("No common batch fits all architectures; inspect hardware/cal_* logs")
    limits = {a: min(budget,(row["reserved_mib"]*1.20+192)/GIB) for a,row in solo.items()}
    measured = [{"processes":1, "relative_work_per_second":1.0}]
    productive = []
    for n in range(2,len(ARCHES)+1):
        previous = [g for g in productive if len(g["arches"]) == n-1]
        if n>2 and not previous:
            break
        for group in combinations(ARCHES,n):
            subsets = [g for g in previous if set(g["arches"]).issubset(group)]
            if n>2 and not subsets:
                continue
            if sum(limits[a]+.4 for a in group) > budget:
                continue
            rows = bench_group(group, batch, limits)
            if not rows:
                continue
            normalized = sum(rows[a]["ips"]/solo[a]["ips"] for a in group)
            entry = dict(processes=n, arches=list(group), relative_work_per_second=normalized,
                         ips={a:rows[a]["ips"] for a in group})
            measured.append(entry)
            if normalized >= 1.08 * max([1.] + [g["relative_work_per_second"] for g in subsets]):
                productive.append(entry)
    winners = max([1] + [g["processes"] for g in productive])
    config = dict(batch=batch, max_processes=winners, per_worker_gib=limits,
                  solo_ips={a:solo[a]["ips"] for a in ARCHES}, measured=measured, productive=productive)
    overlap = HARDWARE/"cache_overlap.json"
    if overlap.exists():
        mixed = read(overlap)
        single = bench_group(["wrn38"], 32, {"wrn38":1.5}, real=False)
        if single and mixed["overlap"]:
            config["cache_comparison"] = dict(wrn_solo_ips=single["wrn38"]["ips"],
                    normalized_sum=mixed["overlap"]/mixed["baseline"] + mixed["student"]["ips"]/single["wrn38"]["ips"])
    save(path,config)
    return config


def worker(name, arch, until, batch, memory):
    cuda()
    cap(memory)
    from train import build, inputs
    data, meta, mean, std = inputs(name)
    specs = read(HARDWARE / "architectures.json")["chosen"]
    assert meta["model"] == name == "dinov2_vitl14" and meta["count"] == 32
    selection = read(P.parent/"teachers"/name/"selected.json")
    assert meta["head_sha256"] == selection["head_sha256"] and selection["val_top1"] == 93.88
    torch.manual_seed(42)
    net = build(arch)
    torch.cuda.manual_seed(42)
    cfg = dict(arch=arch, spec=specs[arch]["spec"], params=specs[arch]["params"], budget=1000000, seed=42,
               epochs=200, warmup=4, batch=batch, lr=.05, opt="sgd", wd=.0005, method="kl", alpha=.7,
               temperature=4, mean=mean, std=std, teacher=name, head_sha256=meta["head_sha256"],
               cache_count=32, dataset_sha256=meta["dataset_sha256"], pretrained_teacher="Meta DINOv2 LVD-142M")
    sunday_enabled = (P/"sunday_2026_12_13"/"policy.json").exists()
    fit(ROOT/arch,cfg,net,*data,stop_epoch=until,
        deadline=None if sunday_enabled else read(P/"schedule.json")["deadline"]-1800)


def run_gate(name, arches, epoch, cfg):
    pending = [a for a in arches if not (ROOT/a/f"stage_{epoch}.json").exists() and not (ROOT/a/"deadline.json").exists()]
    cutoff = read(P/"schedule.json")["deadline"]-1800
    active = {}
    limits = cfg["per_worker_gib"]
    while pending or active:
        for a,p in list(active.items()):
            if p.poll() is not None:
                del active[a]
                if p.returncode:
                    for peer in active.values():
                        peer.wait()
                    raise RuntimeError(f"{a} failed. Inspect {ROOT/a/'worker.log'}")
        if pending and len(active)<cfg["max_processes"]:
            if time.time() >= cutoff:
                pending.clear()
                continue
            free = telemetry()["memory.free"]/GIB
            group_budget = (cfg["admission_gib"] if "admission_gib" in cfg else float("inf"))
            groups = sorted(cfg["productive"],key=lambda g:g["relative_work_per_second"],reverse=True)
            available = set(active) | set(pending)
            eligible = [g["arches"] for g in groups if set(active)<set(g["arches"])<=available
                        and sum(limits[a]+.4 for a in g["arches"])<=group_budget
                        and sum(limits[a]+.4 for a in g["arches"] if a not in active)+1.5<=free]
            if not active:
                eligible.extend([[a] for a in pending if free>=limits[a]+1.9])
            arch = next((a for group in eligible for a in group if a in pending),None)
            if arch:
                (ROOT/arch).mkdir(exist_ok=True)
                args = ["--model",name,"--arch",arch,"--until",epoch,"--batch",cfg["batch"],"--gib",limits[arch]]
                active[arch] = launch("stages.py", args, ROOT/arch/"worker.log")
                pending.remove(arch)
                log(ROOT,f"Stage {epoch}: started {arch} PID {active[arch].pid}")
                continue
        time.sleep(2)
    results = {}
    for a in arches:
        for path in (ROOT/a/f"stage_{epoch}.json",ROOT/a/"deadline.json"):
            if path.exists():
                results[a] = read(path)
                break
    return results


def promotions(rows, count):
    ranked = sorted(rows, key=lambda a: rows[a]["last5"], reverse=True)
    if count <= 1 or len(ranked)<=count:
        return ranked[:count]
    chosen = ranked[:count-1]
    return chosen+[max(ranked[count-1:],key=lambda a: rows[a]["last5"]+max(0,min(2,rows[a]["gain10"]*.5)))]


def campaign(name):
    ROOT.mkdir(exist_ok=True)
    decision = ROOT / "winner.json"
    if decision.exists():
        return read(decision)
    if not (CACHE/name/"manifest.json").exists():
        raise RuntimeError("Complete cache required")
    cfg = calibrate()
    cfg["admission_gib"] = (telemetry()["memory.free"]-1536)/GIB
    first = run_gate(name,ARCHES,25,cfg)
    if (P/"sunday_2026_12_13"/"policy.json").exists() and len(first)==len(ARCHES):
        from sunday import campaign as sunday_campaign
        sunday_campaign()
    if not first:
        raise RuntimeError("Deadline reached before any student produced a checkpoint")
    deadline = read(P/"schedule.json")["deadline"]
    seconds = {a:r["minutes"]*60/25 for a,r in first.items()}
    midfile = ROOT/"promote_100.json"
    if not midfile.exists():
        k = 3
        while k>1:
            names = promotions(first,k)
            cost = 75*sum(seconds[a] for a in names)+100*max(seconds[a] for a in names)
            if time.time()+1.12*cost+1800 <= deadline:
                break
            k-=1
        save(midfile,promotions(first,k) if time.time()<deadline-1800 else [])
    second = run_gate(name,read(midfile),100,cfg)
    endfile = ROOT/"promote_200.json"
    if not endfile.exists():
        names = promotions(second,2)
        if time.time()+112*sum(seconds[a] for a in names)+1800 > deadline:
            names = promotions(second,1)
        save(endfile,names if time.time()<deadline-1800 else [])
    final = run_gate(name,read(endfile),200,cfg)
    all_results = {**first, **second, **final}
    arch = max(all_results,key=lambda a:all_results[a]["val_top1"])
    result = dict(key="comparison/"+arch,**all_results[arch])
    save(decision,result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch",choices=ARCHES,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--until",type=int,choices=(25,100,200),required=True)
    p.add_argument("--batch",type=int,required=True)
    p.add_argument("--gib",type=float,required=True)
    args=p.parse_args()
    from sunday import POLICY, STOP, campaign as sunday_campaign, results25
    if not POLICY.exists() or time.time()<STOP:
        worker(args.model,args.arch,args.until,args.batch,args.gib)
    if POLICY.exists() and args.until==25 and len(results25())==len(ARCHES):
        torch.cuda.empty_cache()
        sunday_campaign()

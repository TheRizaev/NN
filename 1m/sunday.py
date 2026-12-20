import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "teachers"))
from runtime import CACHE, common, cuda, lock, log, models, save, torch
from stages import ARCHES, HARDWARE, ROOT, promotions, read, worker
from families import make
from gpu_bench import cap, telemetry
from fit import fit

OUT = P / "sunday_2026_12_13"
POLICY = OUT / "policy.json"
ZONE = timezone(timedelta(hours=5))
STOP = datetime(2026, 12, 14, tzinfo=ZONE).timestamp()
NAME = "dinov2_vitl14"


def results25():
    return {a:read(ROOT/a/"stage_25.json") for a in ARCHES if (ROOT/a/"stage_25.json").exists()}


def build_small(arch, spec):
    if arch == "wrn38":
        return models.WRN(spec["width"], 2)
    return make(arch, spec)


def small_spec(arch):
    base = read(HARDWARE/"architectures.json")["chosen"][arch]["spec"]
    if arch == "sep131":
        choices = [dict(width=91, depth=3)]
    elif arch == "dense24":
        choices = [dict(growth=g,depth=base["depth"]) for g in range(4,33,2)]
    elif arch == "sep_deep":
        choices = [dict(width=w,depth=base["depth"]) for w in range(16,100,2)]
    else:
        step = {"resnext":16,"inverted":8,"wrn38":2}[arch]
        choices = [dict(width=w) for w in range(step,129,step)]
    with torch.device("meta"):
        options = [(common.count_params(build_small(arch,s)),s) for s in choices]
    params,spec = max((x for x in options if x[0]<=500000),key=lambda x:x[0])
    return spec,params


def key(arch, temp, alpha):
    return f"{arch}_T{temp}_a{alpha}"


def jobfolder(budget, arch, temp, alpha, method="kl"):
    if method != "kl":
        return OUT/"recipes"/str(budget)/(key(arch,temp,alpha)+"_"+method)
    return ROOT/arch if budget==1000000 else OUT/"p500k"/key(arch,temp,alpha)


def train_job(budget,arch,stop,temp,alpha,method="kl"):
    if time.time()>=STOP:
        return
    capacity=read(HARDWARE/"student_capacity.json")
    if budget == 1000000 and method == "kl":
        worker(NAME,arch,stop,capacity["batch"],capacity["per_worker_gib"][arch])
        return
    from train import build, inputs
    cuda()
    cap()
    args, meta, mean, std = inputs(NAME)
    torch.manual_seed(42)
    if budget == 500000:
        spec,params = small_spec(arch)
        net=build_small(arch,spec).to("cuda",memory_format=torch.channels_last)
    else:
        entry=read(HARDWARE/"architectures.json")["chosen"][arch]
        spec,params=entry["spec"],entry["params"]
        net=build(arch)
    torch.cuda.manual_seed(42)
    assert common.count_params(net)==sum(p.numel() for p in net.parameters())==params<=budget
    assert meta["count"]==32 and meta["head_sha256"]==read(P.parent/"teachers"/NAME/"selected.json")["head_sha256"]
    cfg=dict(arch=arch,spec=spec,params=params,budget=budget,epochs=200,warmup=4,batch=capacity["batch"],
             lr=.05,opt="sgd",wd=.0005,method=method,alpha=alpha,temperature=temp,mean=mean,std=std,
             teacher=NAME,head_sha256=meta["head_sha256"],cache_count=32,dataset_sha256=meta["dataset_sha256"],
             pretrained_teacher="Meta DINOv2 LVD-142M",seed=42)
    fit(jobfolder(budget,arch,temp,alpha,method),cfg,net,*args,stop_epoch=stop)


def launch(budget,arch,stop,temp=4,alpha=.7,method="kl"):
    folder=jobfolder(budget,arch,temp,alpha,method)
    if (folder/"cancelled.json").exists():
        return None
    result=folder/f"stage_{stop}.json"
    if result.exists():
        return read(result)
    token=f"{budget}_{key(arch,temp,alpha)}_e{stop}"
    if method != "kl":
        token += "_"+method
    attempts=OUT/(token+"_attempts.json")
    tries=read(attempts)["failures"] if attempts.exists() else 0
    while tries<2 and time.time()<STOP:
        if telemetry()["memory.free"] < 3700:
            time.sleep(15)
            continue
        folder.mkdir(exist_ok=True,parents=True)
        args=[sys.executable,"-u",str(Path(__file__).resolve()),"--job",str(budget),arch,str(stop),str(temp),str(alpha),"--method",method]
        with (folder/"sunday_worker.log").open("a",encoding="utf-8") as output:
            if time.time()>=STOP:
                return None
            proc=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT)
            save(OUT/"active.json",dict(job=token,pid=proc.pid,manager_pid=os.getpid(),start=time.time()))
            log(OUT,f"Starting {token}, PID {proc.pid}")
            code=proc.wait()
        if code==0 and result.exists():
            return read(result)
        if time.time()>=STOP:
            return None
        tries+=1
        save(attempts,dict(failures=tries,exit_code=code))
        log(OUT,f"{token} failed, attempt {tries}/2; see {folder}/sunday_worker.log")
    return None


def screening_table(first):
    rows=[]
    for arch,r in first.items():
        with (ROOT/arch/"history.csv").open(newline="") as f:
            h=list(csv.DictReader(f))[:25]
        rows.append(dict(arch=arch,params=r["params"],loss25=h[-1]["loss"],best_epoch=r["best_epoch"],
                         best_val_top1=r["val_top1"],val_top5_at_best=r["val_top5"],last5=r["last5"],
                         gain10=r["gain10"],seconds_per_epoch=r["minutes"]*60/25,
                         projected_200_hours=r["minutes"]*200/25/60))
    save(OUT/"screening_1m.json",rows)


def campaign():
    with lock(OUT/"manager"):
        if (OUT/"done.json").exists():
            return
        first=results25()
        if len(first)!=6:
            raise RuntimeError("Sunday handoff requires six finished screens")
        screening_table(first)
        shortlist=promotions(first,3)
        save(OUT/"shortlist.json",shortlist)
        leader=shortlist[0]
        primary=launch(1000000,leader,200)
        small_folder=jobfolder(500000,"sep131",4,.7)
        small25=None
        if (small_folder/"stage_25.json").exists():
            small25=read(small_folder/"stage_25.json")
        elif not (small_folder/"stage_200.json").exists() and time.time()+1.35*first["sep131"]["minutes"]*60+600<STOP:
            small25=launch(500000,"sep131",25)
        wrn_seconds=first["wrn38"]["minutes"]*60/25*175
        wrn=primary if leader=="wrn38" else None
        if leader!="wrn38" and small25:
            small_seconds=small25["minutes"]*60/25*175
            if time.time()+1.12*(wrn_seconds+small_seconds)+600 < STOP:
                wrn=launch(1000000,"wrn38",200)
        small200=launch(500000,"sep131",200)
        finalist="sep131" if small200 else None
        if leader!="wrn38" and not wrn and time.time()+1.12*wrn_seconds < STOP:
            wrn=launch(1000000,"wrn38",200)

        completed={a:read(ROOT/a/"stage_200.json") for a in ARCHES if (ROOT/a/"stage_200.json").exists()}
        if not completed:
            for arch in shortlist:
                if arch!=leader:
                    result=launch(1000000,arch,200)
                    if result:
                        completed[arch]=result
                        break
        if not small200 and not (small_folder/"cancelled.json").exists() and time.time()<STOP:
            if launch(500000,"sep_deep",200):
                finalist="sep_deep"
        from temperature_trial import PLAN, after_required
        if PLAN.exists():
            after_required()
        elif completed and finalist:
            best=max(completed,key=lambda a:completed[a]["val_top1"])
            seconds=first[best]["minutes"]*60
            comparisons={"arch":best,"seed":42,"epochs":25,"kl":first[best]["val_top1"]}
            for method in ("dkd","logit_standardization"):
                path=jobfolder(1000000,best,4,.7,method)/"stage_25.json"
                if not path.exists() and time.time()+1.15*seconds+300>=STOP:
                    continue
                result=launch(1000000,best,25,method=method)
                if result:
                    comparisons[method]=result["val_top1"]
            save(OUT/"recipe_comparison.json",comparisons)
            for arch in dict.fromkeys([best,"sep_deep","dense24"]):
                if arch in ("sep131",finalist) or time.time()+1.15*first[arch]["minutes"]*60+300>=STOP:
                    continue
                screened=launch(500000,arch,25)
                if screened and small25 and screened["last5"]>small25["last5"]:
                    launch(500000,arch,200)
        mid=[a for a in ARCHES if (ROOT/a/"stage_100.json").exists()]
        full=[a for a in ARCHES if (ROOT/a/"stage_200.json").exists()]
        save(ROOT/"promote_100.json",mid)
        save(ROOT/"promote_200.json",full)
        save(OUT/"done.json",dict(complete_1m=full,complete_500k=finalist,finished=time.time()))
        save(OUT/"active.json",dict(stage="finished",manager_pid=os.getpid()))
        log(OUT,f"Finished Sunday programme: 1M {full}, 500K {finalist}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--job",nargs=5,required=True)
    parser.add_argument("--method",choices=("kl","dkd","logit_standardization"),default="kl")
    options=parser.parse_args()
    budget,arch,stop,temp,alpha=options.job
    if arch not in ARCHES or int(budget) not in (500000,1000000):
        raise ValueError("Unknown Sunday job")
    from temperature_trial import PLAN, after_required
    mandatory = (int(budget),arch,int(stop),int(temp),float(alpha),options.method) in (
        (1000000,"wrn38",200,4,.7,"kl"), (500000,"sep131",25,4,.7,"kl"),
        (500000,"sep131",200,4,.7,"kl"))
    if (jobfolder(int(budget),arch,int(temp),float(alpha),options.method)/"cancelled.json").exists():
        after_required()
    elif not PLAN.exists() or mandatory:
        train_job(int(budget),arch,int(stop),int(temp),float(alpha),options.method)
        if mandatory and int(stop)==200 and PLAN.exists():
            torch.cuda.empty_cache()
            after_required()

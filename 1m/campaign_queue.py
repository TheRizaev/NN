import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEACHERS = HERE.parent / "teachers"
sys.path.insert(0, str(TEACHERS))
from runtime import CACHE, lock, log, save


def run(script, *args):
    cmd = [sys.executable, "-u", str(script), *args]
    log(HERE, f"Starting {script.name} {' '.join(args)}")
    for attempt in range(3):
        with (HERE / "workers.log").open("a", encoding="utf-8") as output:
            process = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT)
            save(HERE / "status.json", dict(stage=script.name, args=args, pid=process.pid, queue_pid=os.getpid()))
            code = process.wait()
        if code == 0:
            return
        log(HERE, f"{script.name} exited {code}, attempt {attempt+1}/3")
        if attempt < 2:
            time.sleep(30)
    raise RuntimeError(f"{script.name} failed; see workers.log")


def main():
    with lock(HERE):
        startfile = HERE / "schedule.json"
        if not startfile.exists():
            save(startfile, dict(start=time.time(), deadline=time.time()+96*3600))
        model = "dinov2_vitl14"
        for candidate in ("dinov2_vitl14", "dinov2_vitb14"):
            model = candidate
            out = TEACHERS / model
            if not (out / "features.json").exists():
                if not (TEACHERS / f"{model}_pretrain.pth").exists():
                    raise FileNotFoundError(f"Missing official weights for {model}")
                run(TEACHERS / "extract.py", "--model", model)
            if (out / "features.json").exists():
                break
        run(TEACHERS / "probe.py", "--model", model)
        run(CACHE / "build.py", "--model", model)
        run(HERE / "train.py", "--campaign", "--model", model)
        save(HERE / "status.json", dict(stage="complete", time=time.time()))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(HERE, f"Stopped: {error}")
        raise

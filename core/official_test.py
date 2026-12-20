import csv
import hashlib
import io
import json
import pickle
import runpy
import traceback
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
MD5 = 'f0ef6b0ae62326f3e7ffdfab6717acfc'
LIMITS = (1000,5000,10000)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def images(w,data):
    blob = (w['DATA']/'test').read_bytes()
    if hashlib.md5(blob).hexdigest()!=MD5:
        raise ValueError('CIFAR-100 test hash mismatch')
    raw = pickle.loads(blob,encoding='bytes')
    pixels = raw[b'data'].reshape(-1,3,32,32)
    y = raw[b'fine_labels']
    if len(pixels)!=10000 or len(y)!=10000:
        raise ValueError('invalid test split')
    return dict(images=torch.from_numpy(pixels).to('cuda',memory_format=torch.channels_last),
                labels=torch.as_tensor(y,device='cuda'),val=torch.arange(10000,device='cuda'),
                mean=data['mean'],std=data['std'])


def save(w,path,record):
    raw = json.dumps(record,indent=2,ensure_ascii=False).encode('utf8')
    w['atomic'](path,lambda f:f.write(raw))


def evaluate(w,folder,r,data,groups,test):
    ck = torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
    budget = r['budget']
    cfg = r['config']
    checkpoint_cfg = json.loads(json.dumps(ck['config']))
    if (ck['epoch'],ck['seed'],ck['val_single'],ck['params'],checkpoint_cfg)!=(
            r['best_epoch'],r['seed'],r['val_single'],r['params'],cfg) or cfg['split_seed']!=42:
        raise ValueError('checkpoint metadata mismatch')
    w['verify_input_stats'](ck,data)
    model = w['build'](budget,cfg['arch'],groups).to('cuda',memory_format=torch.channels_last)
    model.load_state_dict(ck['state_dict'],strict=True)
    model.eval()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0<params<=budget or params!=r['params'] or not all(p.is_cuda for p in model.parameters()):
        raise ValueError('parameter count or CUDA mismatch')
    if any(not torch.equal(v,groups.cuda()) for k,v in model.named_buffers() if k.split('.')[-1]=='groups'):
        raise ValueError('wrong superclass mapping')
    val,top5 = w['validate'](model,data,False,128)
    if abs(val-r['val_single'])>.101:
        raise ValueError(f"validation mismatch {val} vs {r['val_single']}")
    if test is None:
        test = images(w,data)
    score,five = w['validate'](model,test,False,128)
    record = dict(name=folder.name,model=cfg['arch'],budget=budget,params=params,seed=r['seed'],
                  checkpoint='best.pt',sha256=w['sha256'](folder/'best.pt'),epoch=ck['epoch'],
                  val_single=r['val_single'],val_fp32=val,val_top5_fp32=top5,
                  test_single=score,test_top5=five,correct=round(score*100),count=10000,
                  test_md5=MD5,views=1,tta=False,ensemble=False,device=torch.cuda.get_device_name(),
                  precision='float32',timestamp=datetime.now(w['TZ']).isoformat(timespec='seconds'))
    save(w,folder/'official_test.json',record)
    print(f"TEST {folder.name} top1={score:.2f} top5={five:.2f}",flush=True)
    return test


def report(w,completed):
    columns = ['name','budget','params','seed','epochs','epoch','test_single','test_top5',
               'correct','count','val_single','sha256','timestamp']
    rows = []
    for folder,r in completed:
        path = folder/'official_test.json'
        if not path.exists():
            continue
        record = read(path)
        record['epochs'] = r['config']['epochs']
        rows.append(record)
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text,fieldnames=columns,extrasaction='ignore')
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda x:x['timestamp'],reverse=True))
    w['atomic'](ROOT/'official_small.csv',lambda f:f.write(text.getvalue().encode('utf8')))
    return len(rows)


def pending(w,data,groups,verify=False):
    completed = [(p.parent,read(p)) for p in OUT.glob('*/result.json')
                 if p.parent.name.startswith(('p1k_','p5k_','p10k_'))]
    completed = [(p,r) for p,r in completed if r['budget'] in LIMITS]
    completed.sort(key=lambda x:(x[0]/'result.json').stat().st_mtime,reverse=True)
    test = None
    errors = {}
    for folder,r in completed:
        path = folder/'official_test.json'
        try:
            if path.exists():
                if verify:
                    record = read(path)
                    if (record['sha256']!=w['sha256'](folder/'best.pt') or record['test_md5']!=MD5
                            or record['count']!=10000 or record['epoch']!=r['best_epoch']
                            or record['views']!=1 or record['tta'] or record['ensemble']):
                        raise ValueError('existing test does not match checkpoint or protocol')
                continue
            test = evaluate(w,folder,r,data,groups,test)
        except Exception:
            errors[folder.name] = traceback.format_exc()
            print('TEST ERROR',folder.name,errors[folder.name],flush=True)
    count = report(w,completed)
    save(w,ROOT/'official_small_status.json',dict(tested=count,completed=len(completed),errors=errors,
         updated=datetime.now(w['TZ']).isoformat(timespec='seconds')))
    print('Official small checks:',count,'/',len(completed),flush=True)
    return not errors


def check_completed(w,data,groups,verify=False):
    with w['exclusive_lock']('official_small.lock'):
        with torch.random.fork_rng(devices=[0]):
            return pending(w,data,groups,verify)


if __name__=='__main__':
    if (ROOT.parent/'axial_policy.py').exists():
        raise SystemExit('Bulk tests disabled. The 1K manager owns the single final evaluation.')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    w = runpy.run_path(str(ROOT/'train.py'))
    raw = w['dataset']()
    ok = check_completed(w,w['load_data'](raw),raw[-1],verify=True)
    raise SystemExit(0 if ok else 1)

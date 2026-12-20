import csv, json, pickle, runpy
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
w = runpy.run_path(str(ROOT.parent/'core'/'train.py'))
ref = ROOT.parent/'param_study/p1k/axial/seed43/best.pt'
dst = ROOT/'axial_study'
dst.mkdir(exist_ok=True)

@torch.inference_mode()
def diagnose():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    assert w['sha256'](ref)=='f68ce8a5269fe2c7ae067070f8364b4571f15aba9008b2009fab97e5b9c4ef5a'
    ck = torch.load(ref,weights_only=True,map_location='cuda')
    raw = w['dataset']()
    data = w['load_data'](raw)
    w['verify_input_stats'](ck,data)
    meta = pickle.loads((w['DATA']/'meta').read_bytes(),encoding='bytes')
    names,coarse = [[x.decode() for x in meta[key]] for key in [b'fine_label_names',b'coarse_label_names']]
    groups = raw[-1].cuda()
    net = w['build'](1000,'axial',groups).to('cuda',memory_format=torch.channels_last).eval()
    net.load_state_dict(ck['state_dict'])
    counts={k:v.numel() for k,v in net.named_parameters()}
    assert sum(counts.values())==992
    y=data['labels'][data['val']]
    x=w['normalize'](data['images'][data['val']],data)
    def forward():
        return torch.cat([net(batch) for batch in x.split(128)])
    def score(z):
        return round(z.argmax(1).eq(y).sum().item()/50,2)
    activity=[torch.zeros(8,device='cuda') for _ in range(3)]
    def hook(module,inp,out):
        activity[list(net.mixes).index(module)].add_((inp[0]>0).float().mean((0,2,3))*len(out))
    hooks = [m.register_forward_hook(hook) for m in net.mixes]
    z=forward()
    for h in hooks:h.remove()
    base=score(z)
    assert base==22.8
    pred=z.argmax(1)
    cm=torch.bincount(100*y+pred,minlength=10000).reshape(100,100)
    diag=cm.diagonal()
    idx=groups[y]
    wrong=pred!=y
    top5=z.topk(5,1).indices.eq(y[:,None]).any(1)
    gprob=torch.zeros(len(y),20,device='cuda').scatter_add_(1,groups.expand(len(y),-1),z.softmax(1))
    by_group={coarse[i]:round((pred[idx==i]==y[idx==i]).sum().item()/2.5,2) for i in range(20)}
    within=z.masked_fill(groups[None,:]!=idx[:,None],-torch.inf)
    off=cm.clone()
    off.fill_diagonal_(0)
    errors=dict(top1=base,top5=round(top5.sum().item()/50,2),errors=int(wrong.sum()),
        same_group_wrong=int((wrong & (groups[pred]==idx)).sum()),
        different_group_wrong=int((groups[pred]!=idx).sum()),
        coarse_top1=round(gprob.argmax(1).eq(idx).sum().item()/50,2),
        oracle_group_top1=score(within),unpredicted=[names[i] for i in (cm.sum(0)==0).nonzero().flatten().tolist()],
        zero_recall=[names[i] for i in (diag==0).nonzero().flatten().tolist()],
        group_fine_top1=by_group,frequent_errors=[(names[j//100],names[j%100],int(off.flatten()[j])) for j in off.flatten().topk(15).indices.tolist()])
    with (dst/'confusion.csv').open('w',newline='',encoding='utf8') as f:
        out=csv.writer(f)
        out.writerow(['true / predicted']+names)
        for name,row in zip(names,cm.tolist()):out.writerow([name]+row)
    ablations={}
    def ablate(label):
        v=score(forward())
        ablations[label]=dict(val=v,drop_pp=round(base-v,2))
    def bypass(module,fn,label):
        h=module.register_forward_hook(fn)
        try:ablate(label)
        finally:h.remove()
    for i in range(3):
        bypass(net.norms[i],lambda m,a,b:torch.zeros_like(b),f'block_{i+1}')
    for m,label in [(net.stem[1],'stem_spatial'),(net.spatial,'shared_spatial')]:
        bypass(m,lambda m,a,b:a[0],label)
    bypass(net.output_norm,lambda m,a,b:torch.zeros_like(b),'last_readout')
    for i in range(4):
        bypass(net.stats[i],lambda m,a,b:torch.zeros_like(b),f'stats_{16>>i}')
    for var,label in [(net.gates,'all_stats'),(net.group_weights,'group_code'),(net.class_weights,'fine_code'),
                      (net.gates[:,0],'stats_a'),(net.gates[:,1],'stats_b')]:
        backup=var.clone()
        var.zero_()
        ablate(label)
        var.copy_(backup)
    assert score(forward())==base
    result=dict(sha256=w['sha256'](ref),params=counts,errors=errors,ablations=ablations,
                active_pct=[[round(v/50,2) for v in vec.tolist()] for vec in activity])
    (dst/'baseline.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))

if __name__=='__main__':
    with w['exclusive_lock']('cuda0.worker.lock'):
        diagnose()

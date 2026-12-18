"""K20 frozen voting alternatives and gain-sensitive switching. No test labels in fitting."""
from stage50_eval_v1 import student,DIRS,setup,Compact,start,ROOT,torch,np,json,read,write,sha256,SEEDS,load_choice,Records
from stage54_llama_fit_v1 import safe_open,BASE
from stage54_llama_core_v1 import data
from stage56_llama_matrix_v1 import FIT,PRE,EVAL,previous
from stage47_complete_bank_v1 import TRAIN,INPUT,BANK
from stage54_opt_scores_v1 import S53
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from pathlib import Path
import time

class Switch(nn.Module):
    def __init__(self,gains):
        super().__init__()
        self.proj=nn.Linear(5120,32)
        self.keys=nn.Linear(32,2)
        self.head=nn.Sequential(nn.Dropout(.15),nn.Linear(64,14))
        self.register_buffer('scale',gains.std().clamp_min(.03))
        self.register_buffer('prior',torch.cat([gains.mean(0)/self.scale,
                   torch.logit((gains>0).float().mean(0).clamp(.05,.95))]))
        for v in self.head[-1].parameters():nn.init.zeros_(v)
    def forward(self,x):
        h=F.gelu(F.layer_norm(self.proj(x.float()*20),(32,)))
        pooled=self.keys(h).transpose(1,2).softmax(-1)@h
        g,w=(self.head(pooled.flatten(1))+self.prior).chunk(2,1)
        return g*self.scale,w

def choose(g,w,threshold=0.,prob=.5):
    good=(g>threshold)&(w>=prob)
    return F.pad(g.masked_fill(~good,-torch.inf),(1,0)).argmax(-1)

def groups(inputs,limit=8192):
    buckets=defaultdict(list)
    for i,x in enumerate(inputs):buckets[len(x)].append(i)
    for n,indices in buckets.items():
        step=min(64,max(1,limit//n))
        for j in range(0,len(indices),step):
            a=indices[j:j+step]
            yield a,torch.tensor([inputs[i] for i in a],device='cuda')

def fit(out,name,emb,inputs,costs,train,dev):
    ids=train+dev
    assert len(train)==256 and len(dev)==32 and len(set(ids))==288
    x=[inputs[i] for i in ids]
    y=torch.tensor([costs[str(i)] for i in ids],device='cuda')
    assert y.shape==(288,8) and y[:256].mean(0).argmin()==0
    gain=y[:,:1]-y[:,1:]
    batches=[(torch.tensor(a,device='cuda'),emb(b)) for a,b in groups(x[:256],4096)]
    valid=[(a,emb(b)) for a,b in groups(x[256:])]
    models=[];history=[]
    for seed in (560579,560580,560581):
        torch.manual_seed(seed)
        m=Switch(gain[:256]).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.03)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=24,eta_min=.0001)
        rng=np.random.default_rng(seed)
        best=None;trace=[]
        for ep in range(1,25):
            m.train()
            for j in rng.permutation(len(batches)):
                ix,z=batches[j]
                for ids0 in torch.randperm(len(ix),device='cuda').split(16):
                    target=gain[ix[ids0]]
                    g,w=m(z[ids0])
                    # An optimistic false switch is more expensive than a missed small win.
                    err=F.smooth_l1_loss(g/m.scale,target/m.scale,reduction='none')
                    risk=1.+.5*((target<0)&(g>0)).float()
                    sign=F.binary_cross_entropy_with_logits(w,(target>0).float(),reduction='none')
                    score=(g/m.scale).softmax(1)
                    loss=((err*risk)+.35*sign).mean()+.15*(score*F.relu(-target/m.scale)).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            scheduler.step()
            m.eval()
            with torch.no_grad():
                gv,wv=torch.empty(2,32,7,device='cuda')
                for a,h in valid:gv[a],wv[a]=m(h)
                picks=choose(gv,wv.sigmoid())
                val=float(y[256:].gather(1,picks[:,None]).mean())
                aux=float(((gv-gain[256:])/m.scale).square().mean()+.35*F.binary_cross_entropy_with_logits(wv,(gain[256:]>0).float()))
                trace.append([ep,val,aux,int((picks!=0).sum())])
                if best is None or (val,aux)<best:
                    best=(val,aux)
                    record=trace[-1]
                    saved={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
        m.load_state_dict(saved)
        models.append(m.requires_grad_(False))
        path=out/f'private_{name}_{seed}.pt'
        with path.open('xb') as f:torch.save(saved,f)
        history.append(dict(seed=seed,best=record,trace=trace,sha256=sha256(path)))
        print(name,seed,record,flush=True)
    return models,history

@torch.no_grad()
def predict(inputs,emb,sm,teachers,switch,default):
    names=['original','soft','utility','inverse','confidence','majority','single0','single1','single2',
           'teacher_mean','gain','gain_only','conservative','fallback256','fallback_greedy']
    dst=torch.zeros(len(inputs),len(names),device='cuda',dtype=torch.long)
    for ix,b in groups(inputs):
        x=emb(b)
        u=sm(x)
        v=u.argmax(-1)
        consensus=(v==v[:,:1]).all(1)
        def fallback(j):return torch.where(consensus,v[:,0],j)
        prob=u.softmax(-1)
        confidence=prob.topk(2).values.diff(dim=-1).neg()
        soft=prob.mean(1)
        counts=F.one_hot(v,num_classes=8).sum(1)
        cost=torch.stack([m(x) for m in teachers]).mean(0)
        estimates=[m(x) for m in switch]
        g=torch.stack([t[0] for t in estimates]).mean(0)
        w=torch.stack([t[1].sigmoid() for t in estimates]).mean(0)
        assert all(t.isfinite().all() for t in (u,g,w,cost))
        dst[ix]=torch.stack([fallback(default),soft.argmax(1),u.mean(1).argmax(1),
           u.sinh().mean(1).argmax(1),(confidence*prob).sum(1).argmax(1),
           (counts+soft*.5).argmax(1),*v.unbind(1),cost.argmin(1),choose(g,w),
           choose(g,w,prob=0.),choose(g,w,.01,.6),fallback(0),fallback(8)],1)
    return dict(zip(names,dst.T.cpu().numpy()))

def run(out,name):
    llama=name=='llama'
    cfg=read(TRAIN/'protocol.json')
    tr,dev=cfg['train_ids'],cfg['selection_ids']
    if llama:
        d=data()
        assert tr==d['train_ids'] and dev==d['selection_ids']
        shard=read(BASE/'model.safetensors.index.json')['weight_map']['model.embed_tokens.weight']
        with safe_open(str(BASE/shard),framework='pt',device='cpu') as f:
            embedding=f.get_tensor('model.embed_tokens.weight').half().cuda()
        emb=lambda x:embedding[x]
        model=Compact(3).cuda()
        sel=read(FIT/'k20_selection.json')
        path=FIT/'private_k20_compact.pt'
        assert sha256(path)==sel['compact']['checkpoint']
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        teachers=[]
        for ck in sel['teachers']:
            assert sha256(FIT/ck['filename'])==ck['sha256']
            teachers.append(load_choice(FIT/ck['filename'],'cuda'))
        default=sel['fallback']
        train={i:d['train'][i]['ids'][:-32] for i in tr+dev}
        cf=ROOT/'runs/stage54_llama_search_20261218_01/private_k20_costs.json'
        assert sha256(cf)==read(FIT/'k20_bank.json')['costs_sha256']
        costs=read(cf)
    else:
        emb,teachers=setup()
        model=student(DIRS['trio'])
        default=1
        src=Records(cfg['data_run'])
        train={i:src[i][0][:-32].tolist() for i in tr+dev}
        cf=TRAIN/'private_costs.json'
        costs=read(cf)['k20_b08']
    model.eval().requires_grad_(False)
    models,hist=fit(out,name,emb,train,costs,tr,dev)
    write(out/f'{name}_fit.json',dict(history=hist,params=sum(p.numel() for m in models for p in m.parameters()),
             default=default,source=sha256(cf),program=sha256(__file__)))
    if llama:
        test=[r['ids'][:r['p']] for r in d['held']]
        assert sha256(EVAL/'private_k20_scores.jsonl')==read(EVAL/'k20_audit.json')['scores']
        labels={z['sample']:z for z in map(json.loads,(EVAL/'private_k20_scores.jsonl').open())}
        votes=[labels[r['sample']]['choices'][3:6] for r in d['held']]
        expected=[labels[r['sample']]['choices'][-1] for r in d['held']]
        old=previous()
        task=PRE/'private_tasks.jsonl'
        prev=[old[i][0] for i in range(len(old))]
    else:
        assert sha256(S53/'private_scores.jsonl')==read(S53/'done.json')['scores']
        test=[r['ids'][:r['prompt_length']] for r in map(json.loads,(S53/'private_inputs.jsonl').open())]
        labels=list(map(json.loads,(S53/'private_scores.jsonl').open()))
        votes=[z['votes'] for z in labels]
        expected=[z['compact'][1] for z in labels]
        task=INPUT
        ev=ROOT/'runs/stage50_eval_20261217_01'
        assert sha256(ev/'private_decisions.npz')==read(ev/'evaluation.json')['decisions_sha256']
        prev=np.load(ev/'private_decisions.npz')['historical'][:,1]
    for key,seq,orig in [('c4',test,expected),('tasks',[r['route_ids'] for r in map(json.loads,task.open())],prev)]:
        a=predict(seq,emb,model,teachers,models,default)
        if key=='c4':
            print(name,'vote differences',np.sum(np.column_stack([a['single'+str(i)] for i in range(3)])!=votes))
            assert np.array_equal(np.column_stack([a['single'+str(i)] for i in range(3)]),votes)
        print(name,key,'original differences',np.sum(a['original']!=orig),flush=True)
        assert np.array_equal(a['original'],orig)
        path=out/f'private_{name}_{key}.npz'
        with path.open('xb') as f:np.savez(f,**a)
        write(out/f'{name}_{key}.json',dict(rows=len(seq),decisions=sha256(path),
              task_source=sha256(task),counts={k:np.bincount(v,minlength=9).tolist() for k,v in a.items()}))
if __name__=='__main__':
    dest=start()
    for name in ('opt','llama'):run(dest,name)

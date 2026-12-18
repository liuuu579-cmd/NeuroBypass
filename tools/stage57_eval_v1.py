"""Six matched MC benchmarks. Include the fixed default on every question."""
from stage57_search_v1 import *
from stage57_fit_v1 import Compact,vote
from stage57_data_v1 import TASKS,NORM
import sys,json,collections
DATA57=ROOT/'runs/stage57_data_20261218_01'
def inputs():
    f=DATA57/'private_tasks.jsonl'
    cfg=read(DATA57/'inputs.json')
    assert sha(f)==cfg['sha256']
    records=list(map(json.loads,f.open()))
    assert collections.Counter(r['task'] for r in records)==TASKS
    return records,cfg
def policy(fit):
    assert read(fit/'status.json')['exit_code']==0
    cfg=read(fit/'selection.json')
    assert cfg['bank']==sha(fit/'k7_bank.json')
    bank=read(fit/'k7_bank.json')
    default=bank['fallback']
    assert cfg['fallback']==default==np.argmin(bank['training800'])
    path=fit/'private_k7_compact.pt'
    assert sha(path)==cfg['compact']['checkpoint']
    model=Compact(3).cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return masks_of(bank),default,model
def choose(rows,indices,model,sm,default):
    # Only a BOS plus the visible common prompt is read here.
    dec=model.model.decoder
    groups=collections.defaultdict(list)
    for i in indices:groups[len(rows[i]['route'])].append(i)
    result={}
    for n,g in groups.items():
        step=min(64,max(1,8192//n))
        for a in range(0,len(g),step):
            sub=g[a:a+step]
            x=torch.tensor([rows[i]['route'] for i in sub],device='cuda')
            obs=dec.embed_tokens(x)+dec.embed_positions.weight[None,2:2+n]
            logits=sm(obs)
            assert logits.isfinite().all()
            v=logits.argmax(-1)
            actions=vote(v,default)
            for i,b,j in zip(sub,v.tolist(),actions.tolist(),strict=True):
                assert j==(b[0] if len(set(b))==1 else default)
                result[i]=(b,j)
    return result
def batch_scores(model,rows,jobs):
    lengths=[len(rows[i]['seq'][a]) for i,a in jobs]
    T=max(lengths)-1
    ids=torch.tensor([rows[i]['seq'][a]+[1]*(T+1-n) for (i,a),n in zip(jobs,lengths)],device='cuda')
    pos=torch.arange(T,device='cuda')[None,:]
    end=torch.tensor(lengths,device='cuda')[:,None]-1
    start=end-torch.tensor([rows[i]['targets'][a] for i,a in jobs],device='cuda')[:,None]
    # Pure causal attention. Right padding is downstream of every scored position.
    h=model.model(input_ids=ids[:,:-1],use_cache=False,return_dict=True).last_hidden_state
    b,t=torch.where((pos>=start)&(pos<end))
    z=model.lm_head(h[b,t]).float().log_softmax(-1)
    y=z.gather(1,ids[b,t+1,None]).squeeze(1)
    f=torch.zeros((len(jobs),T),device='cuda',dtype=torch.float64)
    f[b,t]=y.double()
    return f.sum(1).tolist()
def single(model,row,a):
    ids=torch.tensor([row['seq'][a]],device='cuda')
    n=row['targets'][a]
    z=model(input_ids=ids[:,:-1],use_cache=False).logits[:,-n:].float().log_softmax(-1)
    return float(z.gather(2,ids[:,-n:,None]).double().sum())
def prediction(r,s):
    return int(np.argmax(np.asarray(s)/r['chars'] if r['task'] in NORM else s))
@torch.inference_mode()
def worker(rank,world,out,fit):
    init(rank,world,out)
    model=load_model()
    rows,cfg=inputs()
    indices=list(range(rank,len(rows),world))
    if fit:
        masks,default,sm=policy(fit)
        picks=choose(rows,indices,model,sm,default)
    else:
        masks=[[]];default=0
        picks={i:([],0) for i in indices}
    buckets=collections.defaultdict(list)
    result={}
    for i in indices:
        for j in sorted({default,picks[i][1]}):
            result[i,j]=[None]*len(rows[i]['seq'])
            for a in range(len(rows[i]['seq'])):buckets[j].append((i,a))
    checks=[];t0=time.monotonic()
    for j,jobs in sorted(buckets.items()):
        jobs.sort(key=lambda ij:len(rows[ij[0]]['seq'][ij[1]]))
        with active(model,masks[j]):
            k=0;progress=0
            while k<len(jobs):
                stop=k+1
                while stop<len(jobs) and stop-k<128:
                    i,a=jobs[stop]
                    if len(rows[i]['seq'][a])*(stop-k+1)>4096:break
                    stop+=1
                batch=jobs[k:stop]
                y=batch_scores(model,rows,batch)
                assert np.isfinite(y).all()
                for (i,a),v in zip(batch,y,strict=True):result[i,j][a]=v
                k=stop
                if k//5000>progress:
                    progress=k//5000;print(rank,j,k,len(jobs),round(time.monotonic()-t0),flush=True)
            for task in TASKS:
                check=next((i for i,a in jobs if rows[i]['task']==task),None)
                if check is not None:
                    r=rows[check];vals=result[check,j]
                    ref=[single(model,r,a) for a in range(len(vals))]
                    delta=float(np.max(np.abs(np.subtract(ref,vals))/r['targets']))
                    assert delta<.15 and np.isfinite(delta)
                    checks.append(dict(task=task,route=j,max_per_token=delta,agree=prediction(r,ref)==prediction(r,vals)))
    f=out/f'private_scores_{rank}.jsonl'
    with f.open('x') as stream:
        for i in indices:
            b,j=picks[i]
            stream.write(json.dumps([i,b,j,result[i,default],result[i,j]],allow_nan=False)+'\n')
    write(out/f'worker_{rank}.json',dict(scores=sha(f),rows=len(indices),program=sha(__file__),
         default=default,checks=checks,inputs=cfg['sha256'],selection=sha(fit/'selection.json') if fit else None))
    print('done',rank,len(indices),flush=True)
if __name__=='__main__':
    launch(worker,None if sys.argv[1]=='dense' else Path(sys.argv[1]).resolve())

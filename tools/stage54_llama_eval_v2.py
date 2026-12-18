"""Frozen full-prompt decisions. One C4 worker and one MC worker per ratio."""
import json
from stage54_llama_fit_v1 import *
from stage54_llama_mc_v1 import evaluate

def policy(fit,k):
    cfg=read(fit/f'k{k}_selection.json')
    f=fit/f'k{k}_bank.json'
    assert sha(f)==cfg['bank']
    bank=read(f)
    default=bank['fallback']
    assert default==cfg['fallback']==int(np.argmin(bank['training800']))
    teachers=[]
    for ck in cfg['teachers']:
        path=fit/ck['filename']
        assert sha(path)==ck['sha256']
        teachers.append(load_choice(path,'cuda'))
    compact=Compact(3).cuda()
    path=fit/f'private_k{k}_compact.pt'
    assert sha(path)==cfg['compact']['checkpoint']
    compact.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    compact.eval().requires_grad_(False)
    def choose(x):
        # [B, T, H]. No continuations, target lengths or LM outputs.
        a=torch.stack([m(x).argmin(-1) for m in teachers],1)
        b=compact(x).argmax(-1)
        return torch.cat((a,b,vote(a,default)[:,None],vote(b,default)[:,None]),1)
    return masks_of(bank),default,choose
@torch.no_grad()
def worker(rank,world,out,fit):
    assert world in (3,6)
    d=start(rank,world,out,False)
    model=load_model()
    k=KS[rank%3];masks,default,choose=policy(fit,k)
    dest=out/f'k{k}_mc'
    if rank<3:
        dest.mkdir()
        def one(x):
            a=choose(x)[0].tolist()
            return dict(static=default,teacher=a[-2],trio=a[-1])
        rep=evaluate(model,tokenizer(),one,masks,dest)
        print(k,'MC',{key:v['mc_macro_accuracy'] for key,v in rep['methods'].items()},flush=True)
        if world==6:return
    rows=d['held']
    assert len(rows)==1024
    path=out/f'private_k{k}_scores.jsonl'
    votes=[]
    for r in rows:
        x=torch.tensor([r['ids'][:r['p']]],device='cuda')
        votes.append(choose(model.model.embed_tokens(x))[0])
    picks=torch.stack(votes).tolist()
    seen=set()
    with path.open('x') as stream:
        for ix,x,p in batches(rows,128):
            full=logp(model,x,p,[])
            nll=-full.gather(-1,x[:,p:,None]).squeeze(-1).double().mean(1)
            z=torch.stack([score(model,x,p,m,full) for m in masks],1)
            assert z.shape==(len(ix),8,2) and z.isfinite().all() and (z>0).all()
            for i,a,v in zip(ix,z.tolist(),nll.tolist(),strict=True):
                assert i not in seen
                seen.add(i)
                stream.write(json.dumps(dict(sample=rows[i]['sample'],p=p,choices=picks[i],full_nll=v,values=a),
                                        allow_nan=False)+'\n')
            if len(seen)%256==0:print('C4',k,len(seen),flush=True)
    assert seen==set(range(1024))
    write(out/f'k{k}_audit.json',dict(k=k,scored=len(seen),scores=sha(path),fit=sha(fit/f'k{k}_selection.json')))
if __name__=='__main__':
    fit=Path(sys.argv[1]).resolve()
    verify_run(fit)
    launch(worker,fit)

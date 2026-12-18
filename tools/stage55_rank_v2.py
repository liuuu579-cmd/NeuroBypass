"""Frozen Llama 2 whole-block SLEB, Shortened-PPL, Shortened-PPL+ and ShortGPT criteria."""
from stage54_llama_core_v1 import *
from torch.nn.functional import cosine_similarity
import hashlib
@torch.no_grad()
def worker(rank,world,out):
    d=start(rank,world,out)
    assert world==3
    ids=read(ROOT/'runs/stage29_literature_20261113_01_main/protocol.json')['calibration_ids']
    assert len(set(ids))==len(ids)==128 and set(ids)<=set(d['train'])-set(d['selection_ids'])
    records=[d['train'][i] for i in ids]
    model=load_model();dec=model.model
    groups=list(batches(records,32,limit=4096))
    # Measure both sides of every decoder block before the final model norm.
    cache={}
    def setup(x):
        if x.shape not in cache:
            kw={}
            def capture(mod,args,kwargs):kw.update(kwargs)
            handle=dec.layers[0].register_forward_pre_hook(capture,with_kwargs=True)
            try:dec(input_ids=x,use_cache=False)
            finally:handle.remove()
            assert kw.get('past_key_value') is None
            cache[x.shape]=kw
        return dec.embed_tokens(x),cache[x.shape]
    def influence():
        bi=torch.zeros(40,device='cuda',dtype=torch.float64)
        for _,x,_ in groups:
            h,kw=setup(x)
            for i,layer in enumerate(dec.layers):
                y=layer(h,**kw)
                bi[i]+=(1-cosine_similarity(h.float(),y.float(),-1)).double().sum()
                h=y
            assert torch.equal(dec.norm(h),dec(x,use_cache=False).last_hidden_state)
        return (bi/sum(x.numel() for _,x,_ in groups)).tolist()
    if rank==0:
        bi=influence()
        print('BI verified',flush=True)
    elapsed=time.monotonic()
    selected=[];history=[]
    count=sum(x[:,1:].numel() for _,x,_ in groups)
    for step in range(20):
        candidates=[i for i in range(2,40) if i not in selected]
        z=torch.zeros(len(candidates),device='cuda',dtype=torch.float64)
        for ix,(_,x,_) in enumerate(groups):
            h,kw=setup(x[:,:-1]);states={}
            for j,layer in enumerate(dec.layers):
                if j not in selected:
                    states[j]=h
                    h=layer(h,**kw)
            for col in range(rank,len(candidates),world):
                i=candidates[col];h=states[i]
                for j in range(i+1,40):
                    if j not in selected:h=dec.layers[j](h,**kw)
                lp=model.lm_head(dec.norm(h)).float().log_softmax(-1)
                if step in (0,19) and ix==0 and col==rank:
                    assert torch.equal(lp,logp(model,x,1,selected+[i]))
                z[col]-=lp.gather(-1,x[:,1:,None]).double().sum()
        values=reduced(z)/count
        ranking=sorted(zip(values.tolist(),candidates))
        if step==0:once=[i for _,i in ranking]
        selected.append(ranking[0][1])
        history.append(dict(layer=selected[-1],nll=ranking[0][0],ranking=ranking))
        if rank==0:print(step+1,'SLEB',selected,ranking[0][0],round(time.monotonic()-elapsed),flush=True)
    if rank==0:
        masks=dict(sleb=selected,shortgpt=sorted(range(2,40),key=lambda i:(bi[i],i))[:20],
                   shortened=once[:20],shortened_plus=[i for i in once if 4<=i<38][:20])
        assert all(len(set(m))==20 and min(m)>=2 and max(m)<40 for m in masks.values())
        write(out/'masks.json',dict(masks=masks,bi=bi,steps=history,calibration_documents=len(ids),
            calibration_ids_sha256=hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).hexdigest(),
            model='Llama 2 13B Base',positions=count,script=sha(__file__),checked_against_direct=True))
    dist.destroy_process_group()
if __name__=='__main__':launch(worker)

"""Fixed K whole-layer greedy search followed by complementary one/two exchanges."""
from stage54_llama_core_v1 import *
def pairs(base):
    return [(a,b) for a in sorted(base) for b in range(2,40) if b not in base]
def exchange(base,*swaps):
    keep,skip=map(set,zip(*swaps))
    ans=tuple(sorted((set(base)-keep)|skip))
    assert len(ans)==len(base)
    return ans

@torch.no_grad()
def worker(rank,world,out):
    d=start(rank,world,out)
    model=load_model()
    calib=[dict(p=128,ids=d['train'][i]['ids'][:160]) for i in d['calib']]
    train=[d['train'][i] for i in d['train_ids']]
    order=sorted(set(d['train'])-set(d['selection_ids']))+d['selection_ids']
    assert len(order)==832 and len(train)==256 and set(d['calib'])<=set(d['train_ids'])
    if rank==0:check(model,calib)
    pool=[(x,p,logp(model,x,p,[])) for _,x,p in batches(calib,32)]
    def estimate(options):
        z=torch.zeros(len(calib),len(options),device='cuda',dtype=torch.float64)
        for j in range(rank,len(options),world):
            z[:,j]=torch.cat([score(model,x,p,options[j],ref)[:,0] for x,p,ref in pool])
        return reduced(z)
    t=time.monotonic()
    def say(*args):
        if rank==0:print(round(time.monotonic()-t,1),*args,flush=True)
    greedy=[];base=()
    for k in range(1,max(KS)+1):
        options=[tuple(sorted((*base,i))) for i in range(2,40) if i not in base]
        z=estimate(options)
        pick=int(z.mean(0).argmin());base=options[pick]
        greedy.append(dict(k=k,skips=base,calibration_kl=float(z[:,pick].mean()),candidates=len(options)))
        say('greedy',greedy[-1])
    if rank==0:write(out/'greedy.json',greedy)
    for k in KS:
        base=greedy[k-1]['skips']
        ab=pairs(base)
        singles=[exchange(base,s) for s in ab]
        z=estimate(singles)
        best=[ab[i] for i in complementary_indices(z,16)]
        doubles=sorted({exchange(base,u,v) for u,v in itertools.combinations(best,2)
                        if u[0]!=v[0] and u[1]!=v[1]})
        say(k,'singles',len(singles),'doubles',len(doubles))
        all_paths=[base]+singles+doubles
        all_cost=np.column_stack([estimate([base]),z,estimate(doubles)]) if doubles else np.column_stack([estimate([base]),z])
        pre=complementary_indices(all_cost,32)
        shortlist=[all_paths[i] for i in pre]
        assert len(set(shortlist))==32
        say(k,'shortlist',len(shortlist))
        z256=shard_docs(model,train,shortlist)[:,:,0]
        top=complementary_indices(z256,8)
        bank=dict(k=k,routes=[dict(index=j,skips=list(shortlist[h]),k=k) for j,h in enumerate(top)],
                  shortlist=shortlist,selected=top,training256=z256.mean(0).tolist(),
                  greedy_skips=base,single_count=len(singles),double_count=len(doubles),calibration=48)
        masks=masks_of(bank)
        costs=shard_docs(model,[d['train'][i] for i in order],masks)[:,:,0]
        avg=costs[:800].mean(0)
        bank.update(fallback=int(avg.argmin()),training800=avg.tolist(),
            train_oracle=float(costs[:800].min(1).mean()),resident=len(set.union(*(set(range(40))-set(m) for m in masks))))
        if rank==0:
            path=out/f'private_k{k}_costs.json'
            write(path,dict(zip(order,costs.tolist())))
            bank['costs_sha256']=sha(path)
            write(out/f'k{k}_bank.json',bank)
        say(k,'bank',avg.tolist(),'fallback',bank['fallback'],'oracle',bank['train_oracle'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':launch(worker)

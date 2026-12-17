"""Independent K16/20/24 Stage19 teachers and Stage50 small votes for Llama."""
from stage54_llama_core_v1 import *
from stage50_fit_v1 import Compact,targets,EPOCHS,BS,LENS,N,SEED,F
from adaptive_choice_core_v3 import SEEDS,fit_choice,load_choice
from safetensors import safe_open

class Quiet:
    def put(self,msg):
        if msg['epoch'] in [0,12,24]:print(msg,flush=True)
def vote(v,default):
    return torch.where((v==v[:,:1]).all(1),v[:,0],default)
def fit_small(out,k,d,emb,teachers,default):
    groups={}
    with torch.no_grad():
        for p,(ids,_) in d['distill'].items():
            x=ids.cuda()
            assert x.shape==(4352,p)
            pred=[]
            for batch in x.split(min(128,8192//p)):
                h=emb[batch]
                pred.append(torch.stack([m(h) for m in teachers],1))
            y=torch.cat(pred)
            assert y.isfinite().all()
            t,v=targets(y,3)
            groups[p]=(x,t,v,vote(v,default))
    torch.manual_seed(SEED)
    model=Compact(3).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,epochs=EPOCHS,steps_per_epoch=N*len(LENS)//BS,pct_start=.12)
    rng=np.random.default_rng(SEED)
    best=-1;history=[]
    gold=torch.cat([groups[p][3][N:] for p in LENS])
    @torch.no_grad()
    def valid():
        model.eval()
        return vote(torch.cat([model(emb[b]).argmax(-1) for p in LENS for b in groups[p][0][N:].split(BS)]),default)
    for epoch in range(1,EPOCHS+1):
        model.train()
        batches=[(p,ix) for p in LENS for ix in torch.randperm(N,device='cuda').split(BS)]
        rng.shuffle(batches)
        total=torch.zeros((),device='cuda')
        for p,ix in batches:
            x,t,h,_=groups[p]
            opt.zero_grad(set_to_none=True)
            y=model(emb[x[ix]])
            soft=F.smooth_l1_loss(y,t[ix],beta=.25)
            kd=-(t[ix].mul(3).softmax(-1)*F.log_softmax(y*3,-1)).sum(-1).mean()
            loss=soft+.5*kd+.1*F.cross_entropy(y.reshape(-1,8)*4,h[ix].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step();schedule.step()
            total+=loss.detach()
        a=valid()
        exact=a==gold
        tp=int((exact&(a!=default)).sum())
        s=int((a!=default).sum());g=int((gold!=default).sum())
        f1=2*tp/(s+g) if s+g else 1.
        agree=float(exact.float().mean())
        record=dict(epoch=epoch,agreement=agree,switches=s,teacher_switches=g,
                    switch_f1=f1,loss=float(total/len(batches)),selection=(agree+f1)/2)
        history.append(record)
        if record['selection']>best:
            best=record['selection'];chosen=record
            saved={key:w.detach().clone().cpu() for key,w in model.state_dict().items()}
            expected=a
    model.load_state_dict(saved)
    assert torch.equal(valid(),expected)
    dest=out/f'private_k{k}_compact.pt'
    with dest.open('xb') as f:torch.save(saved,f)
    return dict(checkpoint=sha(dest),history=history,best=chosen,seed=SEED,
        parameters=sum(p.numel() for p in model.parameters()),empty_switch_f1=1.)

def worker(rank,world,out,search):
    assert world==3
    k=KS[rank]
    d=start(rank,world,out,False)
    device=f'cuda:{rank}'
    cfg=dict(train_ids=d['train_ids'],selection_ids=d['selection_ids'],lane='codebook',epochs=24)
    name=f'k{k}'
    bank=read(search/f'{name}_bank.json')
    masks_of(bank)
    write(out/f'{name}_bank.json',bank)
    cost_file=search/f'private_{name}_costs.json'
    assert sha(cost_file)==bank['costs_sha256']
    costs={int(i):v for i,v in read(cost_file).items()}
    shard=read(BASE/'model.safetensors.index.json')['weight_map']['model.embed_tokens.weight']
    with safe_open(str(BASE/shard),framework='pt',device='cpu') as f:
        emb=f.get_tensor('model.embed_tokens.weight').half().cuda()
    ids=cfg['train_ids']+cfg['selection_ids']
    features={i:emb[torch.tensor([d['train'][i]['ids'][:-32]],device=device)].cpu() for i in ids}
    teachers=[];checks=[]
    for seed in SEEDS:
        result=fit_choice(out,name,bank,costs,features,cfg,seed,True,device,Quiet(),rank)
        best=result['best']
        assert sha(best['path'])==best['sha256']
        checks.append(dict(seed=seed,filename=Path(best['path']).name,epoch=best['epoch'],sha256=best['sha256']))
        teachers.append(load_choice(best['path'],device))
    compact=fit_small(out,k,d,emb,teachers,bank['fallback'])
    write(out/f'{name}_selection.json',dict(k=k,bank=sha(out/f'{name}_bank.json'),teachers=checks,
                                           compact=compact,fallback=bank['fallback']))
    print(k,'teachers',[c['epoch'] for c in checks],'compact',compact['best'],flush=True)
if __name__=='__main__':
    search=Path(sys.argv[1]).resolve()
    verify_run(search)
    launch(worker,search)

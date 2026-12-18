"""OPT 6.7B K7. Refit Stage19 teachers and Stage50/54 three students at width 4096."""
from stage57_search_v1 import *
from stage50_fit_v1 import targets,EPOCHS,BS,LENS,N,SEED,F,ParallelLinear,DATA
from adaptive_choice_core_v3 import SEEDS,cpu_fit_predictions,StaticSwapRouter,sha256
import torch.nn as nn
import hashlib,math,gc,sys

class Compact(nn.Module):
    """Independent width-16 models use batched matrix products. Single model uses width 48."""
    def __init__(self,g):
        super().__init__()
        self.g=g
        w=self.w=48//g
        self.project=nn.Linear(4096,48)
        self.att=ParallelLinear(g,w,2)
        self.mix=ParallelLinear(g,2*w,2*w)
        self.head=ParallelLinear(g,2*w,8)
        self.register_buffer('offset',torch.zeros(1,1,8))
    def forward(self,x):
        n,t,_=x.shape
        h=self.project(x.float()*20).view(n,t,self.g,self.w)
        h=F.gelu(F.layer_norm(h,(self.w,)))
        h=h.permute(2,0,1,3).reshape(self.g,n*t,self.w)
        weights=self.att(h).view(self.g*n,t,2).transpose(1,2).softmax(-1)
        pooled=torch.bmm(weights,h.reshape(self.g*n,t,self.w)).view(self.g,n,2*self.w)
        state=F.gelu(self.mix(pooled))
        return self.head(state).transpose(0,1)+self.offset

def load_choice(path,device):
    record=torch.load(path,map_location='cpu',weights_only=True)
    model=StaticSwapRouter(record['candidates'],input_dim=4096,width=record['width'],observe=record['observe']).to(device)
    model.load_state_dict(record['state_dict']);model.eval().requires_grad_(False)
    return model


def fit_choice(out,name,bank,costs_by_id,embeddings,cfg,seed,observe,device,messages,rank):
    """Paired residual regressors; targets are full-mask KL, never layer sums."""
    train=cfg['train_ids'];selection=cfg['selection_ids'];arm='prompt' if observe else 'constant'
    train_cost=torch.tensor([costs_by_id[i] for i in train],dtype=torch.float32)
    target=train_cost-train_cost[:,:1];scale=target[:,1:].std().clamp_min(.03)
    torch.manual_seed(seed);router=StaticSwapRouter(len(bank['routes']),input_dim=4096,width=128,observe=observe).to(device)
    router.prior.copy_(target.mean(0).to(device));router.scale.copy_(scale.to(device))
    initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in router.state_dict().values())).hexdigest()
    optimizer=torch.optim.AdamW(router.parameters(),lr=2e-4,weight_decay=.01)
    per_epoch=math.ceil(len(train)/16);total=per_epoch*cfg['epochs']
    def schedule(n):
        warm=max(1,total//20)
        return (n+1)/warm if n<warm else .1+.9*.5*(1+math.cos(math.pi*(n-warm)/max(1,total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule);history=[];best=math.inf;checkpoint=None
    key=f'{name}_{arm}_s{seed}';started=time.monotonic()
    selection_cost=np.array([costs_by_id[i] for i in selection])
    for epoch in range(cfg['epochs']+1):
        losses=[]
        if epoch:
            router.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+10*epoch)).tolist()
            for offset in range(0,len(order),16):
                batch=order[offset:offset+16];pending=sorted(batch,key=lambda i:embeddings[train[i]].shape[1]);optimizer.zero_grad(set_to_none=True)
                batch_loss=0.
                while pending:
                    sub=[pending.pop(0)]
                    while pending and (len(sub)+1)*embeddings[train[pending[0]]].shape[1]<=4096:sub.append(pending.pop(0))
                    length=max(embeddings[train[i]].shape[1] for i in sub) if observe else 1
                    x=torch.zeros(len(sub),length,4096,dtype=torch.float16,device=device);valid=torch.zeros(len(sub),length,dtype=torch.bool,device=device)
                    if observe:
                        for j,i in enumerate(sub):
                            val=embeddings[train[i]][0];x[j,:len(val)]=val.to(device);valid[j,:len(val)]=True
                    else:valid[:]=True
                    pred=router(x,valid);loss=F.smooth_l1_loss(pred[:,1:]/scale.to(device),target[sub,1:].to(device)/scale.to(device))*len(sub)/len(batch)
                    assert torch.isfinite(loss);loss.backward();batch_loss+=float(loss.detach())
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(router.parameters(),1.))
                optimizer.step();sched.step();losses.append(batch_loss)
        row={'epoch':epoch,'loss':float(np.mean(losses)) if losses else 0.}
        if epoch in (0,1) or epoch%4==0 or epoch==cfg['epochs']:
            router.eval();scores=cpu_fit_predictions(router,embeddings,selection,device)
            if cfg['lane']=='budget':
                # One checkpoint serves a predeclared range of cost penalties;
                # choose by regret relative to the same bank at each penalty.
                penalties=cfg['penalty_grid'];work=np.array([(40-r['k'])/40 for r in bank['routes']]);regrets=[]
                for penalty in penalties:
                    indices=choose_cost(scores,bank,penalty).numpy()
                    objective=selection_cost+penalty*work[None]
                    regrets.append(float(np.mean(objective[np.arange(len(indices)),indices]-objective.min(1))))
                value=float(np.mean(regrets));row['selection_penalized_regret']=value
            else:
                indices=scores.argmin(-1).numpy();value=float(selection_cost[np.arange(len(indices)),indices].mean());row['selection_kl']=value
            if value<best:
                path=out/f'private_{key}_e{epoch:03d}.pth'
                with path.open('xb') as stream:torch.save({'state_dict':router.state_dict(),'candidates':len(bank['routes']),
                    'width':128,'observe':observe,'seed':seed,'epoch':epoch,'bank_sha256':sha256(out/f'{name}_bank.json')},stream)
                best=value;checkpoint={'path':str(path),'sha256':sha256(path),'epoch':epoch,'selection_objective':value}
        history.append(row);messages.put({'kind':'progress','rank':rank,'phase':'fit','lane':cfg['lane'],'name':name,'arm':arm,'seed':seed,**row})
    write(out/f'{key}_history.json',history)
    saved=load_choice(checkpoint['path'],device)
    chosen=cpu_fit_predictions(saved,embeddings,train,device).argmin(-1).numpy()
    train_selected=float(train_cost[np.arange(len(chosen)),chosen].mean())
    result={'arm':arm,'name':name,'seed':seed,'initial_sha256':initial,'best':checkpoint,
        'parameters':sum(p.numel() for p in router.parameters()),'updates':total,'epochs':cfg['epochs'],
        'train_selected_kl':train_selected,'train_bank_best_kl':float(train_cost.min(-1).values.mean()),
        'seconds':time.monotonic()-started,'scale':float(scale)}
    write(out/f'{key}_fit.json',result)
    del router,saved,optimizer;gc.collect();torch.cuda.empty_cache();return result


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
                h=emb(batch)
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
        return vote(torch.cat([model(emb(b)).argmax(-1) for p in LENS for b in groups[p][0][N:].split(BS)]),default)
    for epoch in range(1,EPOCHS+1):
        model.train()
        batches=[(p,ix) for p in LENS for ix in torch.randperm(N,device='cuda').split(BS)]
        rng.shuffle(batches)
        total=torch.zeros((),device='cuda')
        for p,ix in batches:
            x,t,h,_=groups[p]
            opt.zero_grad(set_to_none=True)
            y=model(emb(x[ix]))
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

def embedder():
    shard=BASE/read(BASE/'pytorch_model.bin.index.json')['weight_map']['decoder.embed_tokens.weight']
    ck=torch.load(shard,map_location='cpu',weights_only=True,mmap=True)
    token,pos=[ck['decoder.embed_'+k+'.weight'].half().cuda() for k in ('tokens','positions')]
    assert token.shape==(50272,4096) and pos.shape==(2050,4096)
    def emb(x):
        return token[x]+pos[None,2:2+x.shape[1]]
    return emb

def run(search):
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    init(0,1,out)
    d=training()
    assert read(search/'complete.json')['passed'] and read(search/'status.json')['exit_code']==0
    bank=read(search/'k7_bank.json')
    masks_of(bank)
    write(out/'k7_bank.json',bank)
    cf=search/'private_k7_costs.json'
    assert sha(cf)==bank['costs_sha256']
    costs={int(i):v for i,v in read(cf).items()}
    cfg=dict(train_ids=d['train_ids'],selection_ids=d['selection_ids'],lane='codebook',epochs=24)
    emb=embedder()
    ids=cfg['train_ids']+cfg['selection_ids']
    features={i:emb(torch.tensor([d['train'][i]['ids'][:-32]],device='cuda')).cpu() for i in ids}
    teachers=[];checks=[]
    for seed in SEEDS:
        result=fit_choice(out,'k7',bank,costs,features,cfg,seed,True,'cuda',Quiet(),0)
        best=result['best']
        assert sha(best['path'])==best['sha256']
        checks.append(dict(seed=seed,filename=Path(best['path']).name,epoch=best['epoch'],sha256=best['sha256']))
        teachers.append(load_choice(best['path'],'cuda'))
    src=DATA/'private_distill.pt'
    assert sha(src)==read(DATA/'distill.json')['cache_sha256']
    distill=torch.load(src,map_location='cpu',weights_only=True)
    d['distill']={p:(x,offset) for p,(x,_,offset) in distill.items()}
    assert sorted(d['distill'])==sorted(LENS)
    compact=fit_small(out,7,d,emb,teachers,bank['fallback'])
    write(out/'selection.json',dict(k=7,bank=sha(out/'k7_bank.json'),teachers=checks,
            compact=compact,fallback=bank['fallback'],program=sha(__file__),prompts_sha=sha(src)))
    print('teachers',[i['epoch'] for i in checks],'compact',compact['best'],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())

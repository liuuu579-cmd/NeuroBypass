"""Stage50 distillation of a full-prompt K20 policy. Only teacher outputs for selection."""
from stage50_data_v1 import torch,np,os,Path,ROOT,read,write,sha256,require,setup,start,N,DEV,LENS,SEED
import time,sys,math
import torch.nn as nn
import torch.nn.functional as F

DATA=ROOT/'runs/stage50_teacher_20261217_01'
EPOCHS=22
BS=128
def consensus(v):
    return torch.where((v[:,0]==v[:,1])&(v[:,1]==v[:,2]),v[:,0],1)

class ParallelLinear(nn.Module):
    def __init__(self,g,i,o):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(g,i,o)/math.sqrt(i))
        self.bias=nn.Parameter(torch.zeros(g,1,o))
    def forward(self,x):
        return torch.baddbmm(self.bias,x,self.weight)

class Compact(nn.Module):
    """Independent width-16 models use batched matrix products. Single model uses width 48."""
    def __init__(self,g):
        super().__init__()
        self.g=g
        w=self.w=48//g
        self.project=nn.Linear(5120,48)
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
    def route(self,x):
        picks=self(x).argmax(-1)
        return picks[:,0] if self.g==1 else consensus(picks)

def targets(y,g):
    if g==3:
        return torch.asinh((y.mean(-1,keepdim=True)-y)/.04),y.argmin(-1)
    # A candidate beats fallback iff every teacher prefers it to its nearest rival.
    s=y.sort(-1).values
    nearest=torch.where(y==s[:,:,:1],s[:,:,1:2],s[:,:,:1])
    margin=(nearest-y).amin(1,keepdim=True)
    margin[:,:,1]=0
    target=torch.asinh(margin/.025)
    hard=consensus(y.argmin(-1))[:,None]
    require(torch.equal(target.argmax(-1),hard),'ties')
    return target,hard

def train(g):
    out=start()
    emb,_=setup()
    meta=read(DATA/'distill.json')
    path=DATA/'private_distill.pt'
    require(read(DATA/'status.json')['exit_code']==0 and sha256(path)==meta['cache_sha256'],'teacher')
    src=torch.load(path,map_location='cuda',weights_only=True)
    torch.manual_seed(SEED)
    model=Compact(g).cuda()
    groups={}
    for p,(x,y,_) in src.items():
        target,hard=targets(y,g)
        groups[p]=(x,target,hard,consensus(y.argmin(-1)))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,epochs=EPOCHS,steps_per_epoch=N*len(LENS)//BS,pct_start=.12)
    rng=np.random.default_rng(SEED)
    best=-1;history=[];started=time.time()
    # Only the single policy calibrates the fallback score. No change to the three-vote rule.
    grid=torch.linspace(-.6,.6,25,device='cuda') if g==1 else torch.zeros(1,device='cuda')
    for ep in range(EPOCHS):
        model.train()
        batches=[(p,ix) for p in LENS for ix in torch.randperm(N,device='cuda').split(BS)]
        rng.shuffle(batches)
        total=torch.zeros((),device='cuda')
        for p,ix in batches:
            x,t,h,_=groups[p]
            opt.zero_grad(set_to_none=True)
            pred=model(emb(x[ix]))
            target=t[ix]
            soft=F.smooth_l1_loss(pred,target,beta=.25)
            kd=-(target.mul(3).softmax(-1)*F.log_softmax(pred*3,-1)).sum(-1).mean()
            hard=F.cross_entropy(pred.reshape(-1,8)*4,h[ix].reshape(-1))
            loss=soft+kd*.5+hard*.1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();schedule.step()
            total+=loss.detach()
        model.eval()
        with torch.no_grad():
            logits=torch.cat([model(emb(b)) for p in LENS for b in groups[p][0][N:].split(BS)])
            gold=torch.cat([groups[p][3][N:] for p in LENS])
            votes=logits.unsqueeze(0).repeat(len(grid),1,1,1)
            votes[:,:,:,1]+=grid[:,None,None]
            choices=votes.argmax(-1)
            ids=choices[:,:,0] if g==1 else consensus(choices[0])[None]
            correct=(ids==gold)
            tp=(correct&(gold!=1)).sum(1)
            f1=2*tp/((ids!=1).sum(1)+(gold!=1).sum())
            agree=correct.float().mean(1)
            criterion=(f1+agree)/2
            ix=int(criterion.argmax())
            rec=dict(epoch=ep+1,loss=float(total/len(batches)),selection=float(criterion[ix]),
                     switch_f1=float(f1[ix]),agreement=float(agree[ix]),offset=float(grid[ix]),
                     switches=int((ids[ix]!=1).sum()),teacher_switches=int((gold!=1).sum()))
            history.append(rec)
            if rec['selection']>best:
                best=rec['selection']
                saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                saved['offset'][0,0,1]=rec['offset']
                chosen=rec
                valid=ids[ix].clone()
            print(rec,round(time.time()-started,2))
    dest=out/'private_compact.pt'
    with dest.open('xb') as f:torch.save(dict(g=g,state=saved),f)
    model.load_state_dict(saved)
    with torch.no_grad():
        check=torch.cat([model.route(emb(b)) for p in LENS for b in groups[p][0][N:].split(BS)])
        require(torch.equal(valid,check),'replay')
    write(out/'fit.json',dict(models=g,width=model.w,seed=SEED,train=N*8,dev=DEV*8,
          n_params=sum(q.numel() for q in model.parameters()),history=history,best=chosen,
          criterion='mean validation agreement and exact switched-route F1',
          script_sha256=sha256(__file__),teacher_meta_sha256=sha256(DATA/'distill.json'),checkpoint_sha256=sha256(dest)))
if __name__=='__main__':train(int(sys.argv[1]))

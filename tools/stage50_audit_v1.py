"""Independent scalar audit of Stage50 inputs, scores, vote packing and timing means."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
import torch,numpy as np
from stage50_eval_v1 import DATA,DIRS,S47,S48,ROOT,read,write,require,sha256,Compact,INPUT,PRO
from stage47_bank_report_v1 import verify
from stage50_ttft_v1 import EV
import sys,statistics
from pathlib import Path
import json

@torch.inference_mode()
def main():
    tt=Path(sys.argv[1])
    q=read(EV/'quality.json')
    ev=read(EV/'evaluation.json')
    fit=torch.load(DATA/'private_distill.pt',map_location='cpu',weights_only=True)
    seen=set();loc=set()
    for p,(x,_,starts) in fit.items():
        for row,offset in zip(x.tolist(),starts.tolist()):
            require(tuple(row) not in seen and offset not in loc,'duplicate')
            seen.add(tuple(row));loc.add(offset)
    require(len(loc)==34816 and max(loc)<Path(PRO['sampling']['corpus']).stat().st_size*.4,'sample')
    for r in map(json.loads,INPUT.open()):
        require(tuple(r['route_ids']) not in seen,'duplicate MC/Wiki')
    for r in map(json.loads,(S48/'private_inputs.jsonl').open()):
        require(tuple(r['ids'][:r['prompt_length']]) not in seen,'duplicate C4')
    # Split the packed student into three separate linear projections and independent heads.
    state=torch.load(DIRS['trio']/'private_compact.pt',map_location='cpu',weights_only=True)['state']
    m=Compact(3).eval();m.load_state_dict(state)
    torch.manual_seed(500583)
    x=torch.randn((7,61,5120))*.03
    outputs=[]
    for i in range(3):
        z=torch.nn.functional.linear(x*20,m.project.weight[i*16:(i+1)*16],m.project.bias[i*16:(i+1)*16])
        z=torch.nn.functional.gelu(torch.nn.functional.layer_norm(z,(16,)))
        def linear(a,f):
            return a@f.weight[i]+f.bias[i]
        w=linear(z,m.att).softmax(1)
        u=(w.transpose(1,2)@z).flatten(1)
        outputs.append(linear(torch.nn.functional.gelu(linear(u,m.mix)),m.head))
    err=float((torch.stack(outputs,1)-m(x)).abs().max())
    require(err<1e-4,'trio')
    predictions=np.load(EV/'private_decisions.npz')
    records,scores,_,_,_=verify(S47,'complete')
    checks=0
    for j,model in enumerate(ev['orders']):
        groups={}
        for i,r in enumerate(records):
            v=scores[i][predictions['historical'][i,j]]
            if r['gold'] is None:
                metric=(-v[0],sum(r['target_lengths']))
            else:
                norm=[1]*len(v) if r['task']=='winogrande' else r['normalization_lengths']
                metric=(int(max(range(len(v)),key=lambda a:v[a]/norm[a])==r['gold']),1)
            groups.setdefault(r['task'],[]).append(metric)
        for t,pairs in groups.items():
            s,n=map(sum,zip(*pairs))
            result=float(np.exp(s/n)) if t=='wikitext_conditional' else s/n*100
            require(abs(result-q['historical']['tasks'][t]['metrics'][model]['value'])<1e-9,t)
            checks+=1
        for metric in ['kl','nll']:
            for tag,n in [('first32',1),('all128',4)]:
                vals=[row[predictions['c4'][r['sample'],j]] for f in S48.glob('private_labels_*.jsonl')
                      for r in map(json.loads,f.open()) for row in r[metric][:n]]
                require(abs(statistics.mean(vals)-q['c4']['metrics'][metric+'_'+tag][model]['value'])<1.e-10,'c4')
                checks+=1
    time=read(tt/'first_token.json')
    require(read(tt/'status.json')['exit_code']==0 and sha256(tt/'private_ms.npz')==time['times_sha256'],'timings')
    ms=np.load(tt/'private_ms.npz')
    all_ms=[]
    for p in time['by_length']:
        require(ms[p].shape==(2,64,4) and (ms[p]>0).all(),'time')
        for j,k in enumerate(time['methods']):
            require(abs(statistics.mean(ms[p][:,:,j].ravel())-time['by_length'][p][k]['mean_ms'])<1e-9,k)
            checks+=1
        all_ms.append(ms[p].mean(0))
    data=np.stack(all_ms)
    rng=np.random.default_rng(500584)
    sample=sum(z[rng.integers(64,size=(5000,64))].mean(1)/4 for z in data)
    pooled=data.mean(axis=(0,1))
    result=dict(passed=True,scalar_checks=checks,unique_distill_prompts=len(seen),trio_max_error=err,analysis_sha256=sha256(__file__),
        mean_ms={k:dict(value=float(pooled[j]),saved_ms=float(pooled[0]-pooled[j]),ci95_saved_ms=np.quantile(sample[:,0]-sample[:,j],[.025,.975]).tolist())
                 for j,k in enumerate(time['methods'])})
    print(result)
    write(tt/'audit.json',result)
if __name__=='__main__':main()

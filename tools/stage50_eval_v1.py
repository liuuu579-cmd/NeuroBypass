"""Deploy the two frozen small policies and collect matched choices and routing-only timings."""
from stage50_data_v1 import *
from stage50_fit_v1 import Compact,consensus,DATA
from stage47_complete_bank_v1 import matrix

DIRS={'single':ROOT/'runs/stage50_single_20261217_01','trio':ROOT/'runs/stage50_trio_20261217_01'}
def student(run):
    rec=read(run/'fit.json')
    require(read(run/'status.json')['exit_code']==0 and sha256(run/'private_compact.pt')==rec['checkpoint_sha256']
        and rec['script_sha256']==sha256(ROOT/'tools/stage50_fit_v1.py')
        and rec['teacher_meta_sha256']==sha256(DATA/'distill.json'),'student')
    data=torch.load(run/'private_compact.pt',map_location='cpu',weights_only=True)
    m=Compact(data['g'])
    m.load_state_dict(data['state'])
    return m.eval().requires_grad_(False).cuda()

def infer(emb,networks,inputs):
    answers=np.full((len(inputs),2),-1,dtype=int)
    by_len={}
    for i,x in enumerate(inputs):
        by_len.setdefault(len(x),[]).append(i)
    for p,idx in by_len.items():
        for j in range(0,len(idx),64):
            ids=idx[j:j+64]
            x=emb(torch.tensor([inputs[i] for i in ids],device='cuda'))
            answers[ids]=torch.stack([m.route(x) for m in networks.values()],1).cpu().numpy()
    require(answers.min()>=0 and answers.max()<8,'inference')
    return answers

def make_policies(teachers,models):
    def original(x):
        return consensus(torch.stack([m(x).argmin(-1) for m in teachers],1))
    def no_pad(x):
        # Same teacher, all valid, no Python assertions that synchronize device and CPU.
        xx=x.float()
        v=[]
        for m in teachers:
            h=m.encoder(m.projection(xx))
            r=m.head((h*m.pool(h).softmax(1)).sum(1))
            c=m.prior[None,1:]+m.scale*r
            v.append(torch.cat((c.new_zeros((len(c),1)),c),1).argmin(1))
        return consensus(torch.stack(v,1))
    return dict(original=original,optimized=no_pad,single=models['single'].route,trio=models['trio'].route)

def benchmark(emb,fn,examples):
    rng=np.random.default_rng(500580)
    timing={}
    for p,ids in examples.items():
        tensors=[emb(torch.tensor([x],device='cuda')) for x in ids]
        samples={k:[] for k in fn}
        for i in range(132):
            x=tensors[i%len(tensors)]
            answers={}
            for k in rng.permutation(list(fn)):
                torch.cuda.synchronize()
                t=time.perf_counter_ns()
                route=fn[k](x).item()
                us=(time.perf_counter_ns()-t)/1000
                answers[k]=route
                if i>=12:samples[k].append(us)
            require(answers['original']==answers['optimized'],'fast policy')
        timing[p]={k:dict(p50_us=float(np.median(v)),p95_us=float(np.percentile(v,95)),mean_us=float(np.mean(v))) for k,v in samples.items()}
        print('timing',p,timing[p])
    return timing

@torch.inference_mode()
def main():
    out=start()
    emb,teachers=setup()
    networks={k:student(d) for k,d in DIRS.items()}
    policies=make_policies(teachers,networks)
    records,_,_,historic=matrix()
    tasks=[r['route_ids'] for r in records]
    require(sha256(S48/'private_inputs.jsonl')==PRO['input_sha256'],'input')
    c4=[r['ids'][:r['prompt_length']] for r in map(json.loads,(S48/'private_inputs.jsonl').open())]
    labels={r['sample']:r['choices'] for f in S48.glob('private_labels_*.jsonl') for r in map(json.loads,f.open())}
    examples={}
    replay=0
    pred={}
    for name,x,old in [('historical',tasks,historic),('c4',c4,np.asarray([labels[i] for i in range(len(c4))]))]:
        a=infer(emb,networks,x)
        for i in range(0,len(x),11):
            h=emb(torch.tensor([x[i]],device='cuda'))
            picks=[int(policies[k](h)) for k in networks]
            require(picks==a[i].tolist(),'batch vs individual')
            default=int(old[i,0]) if len(set(old[i]))==1 else 1
            require(int(policies['optimized'](h))==default,'teacher mismatch')
            replay+=1
        pred[name]=a
        print('inferred',name,a.shape)
    for p in (16,64,128,256,512):
        examples[p]=[x for x in c4+tasks if len(x)==p][:24]
        require(len(examples[p])==24,'examples')
    params={k:sum(p.numel() for p in net.parameters()) for k,net in dict(teacher=torch.nn.ModuleList(teachers),**networks).items()}
    timing=benchmark(emb,policies,examples)
    path=out/'private_decisions.npz'
    with path.open('xb') as f:np.savez(f,**pred)
    write(out/'evaluation.json',dict(orders=list(networks),decisions_sha256=sha256(path),checked=replay,
        parameters=params,timing=timing,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        methodology='Batch 1 FP16 OPT embeddings ready on GPU to chosen index on CPU. 12 warmup and 120 samples per length per model, randomized order each round. No OPT blocks.',
        hashes={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__),ROOT/'tools/stage50_data_v1.py',
            DATA/'distill.json',S47/'complete_summary.json',S48/'done.json',*[d/'fit.json' for d in DIRS.values()]]}))
if __name__=='__main__':main()

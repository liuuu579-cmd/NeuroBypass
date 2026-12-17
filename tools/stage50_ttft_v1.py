"""Matched TTFT. One call per prompt and policy per round. No persistent cache across prompts."""
from stage50_eval_v1 import *
from prompt_fixed_core_v1 import FixedRouteSession,raw_prompt_embeddings
from transformers import AutoModelForCausalLM

EV=ROOT/'runs/stage50_eval_20261217_01'
NAMES=['optimized','single','trio','fixed800']
@torch.inference_mode()
def request(model,policies,masks,name,x,expected,check=False):
    torch.cuda.synchronize()
    t=time.perf_counter_ns()
    route=1 if name=='fixed800' else int(policies[name](raw_prompt_embeddings(model,x)).item())
    session=FixedRouteSession(model,masks[route])
    first=session.forward(x)[:,-1,:].argmax(-1).item()
    elapsed=(time.perf_counter_ns()-t)/1e6
    require(route==expected and session.cache_bytes()==20*x.shape[1]*5120*4,'cache or route mismatch')
    if check:
        session.forward(x.new_tensor([[first]]))
        require(session.cache_bytes()==20*(x.shape[1]+1)*5120*4,'decode')
    return elapsed,first

def stats(z,rng):
    # Paired document resampling within prompt length after averaging two rounds.
    mean=z.mean(0)
    sample=z[rng.integers(len(z),size=(5000,len(z)))].mean(1)
    return {k:dict(mean_ms=float(mean[i]),median_ms=float(np.median(z[:,i])),
        saved_ms_vs_teacher=float(mean[0]-mean[i]),ci95_saved_ms=np.quantile(sample[:,0]-sample[:,i],[.025,.975]).tolist())
        for i,k in enumerate(NAMES)}

@torch.inference_mode()
def main():
    out=start()
    rng=np.random.default_rng(500582)
    require(read(EV/'status.json')['exit_code']==0 and sha256(EV/'private_decisions.npz')==read(EV/'evaluation.json')['decisions_sha256'],'inputs')
    for f in MODEL.glob('pytorch_model-*.bin'):
        require(sha256(f)==PRO['source_sha256'][str(f)],'opt hash')
    emb,teachers=setup()
    networks={k:student(d) for k,d in DIRS.items()}
    policies=make_policies(teachers,networks)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),torch_dtype=torch.float16,attn_implementation='sdpa',
              local_files_only=True).eval().requires_grad_(False).cuda()
    pads=read(BANK)['routes']
    masks=[v['skips'] for v in pads]
    require(len(masks)==8 and all(len(set(m))==20 for m in masks),'bank')
    require(sha256(S48/'private_inputs.jsonl')==PRO['input_sha256'],'inputs')
    lines=list(map(json.loads,(S48/'private_inputs.jsonl').open()))
    old={r['sample']:r['choices'] for f in S48.glob('private_labels_*.jsonl') for r in map(json.loads,f.open())}
    a=np.load(EV/'private_decisions.npz')['c4']
    times={};array={}
    for p in [64,128,256,512]:
        subset=rng.choice([i for i,r in enumerate(lines) if r['prompt_length']==p],70,replace=False)
        inputs=[torch.tensor([lines[i]['ids'][:p]],device='cuda') for i in subset]
        require(torch.equal(raw_prompt_embeddings(model,inputs[0]),emb(inputs[0])),'embedding')
        elapsed=np.zeros((2,64,len(NAMES)))
        outputs={}
        for round_id in range(2):
            order=list(range(6))+list(rng.permutation(np.arange(6,70)))
            for j in order:
                i=subset[j]
                targets=[old[i][0] if len(set(old[i]))==1 else 1,*a[i],1]
                for k in rng.permutation(len(NAMES)):
                    duration,first=request(model,policies,masks,NAMES[k],inputs[j],targets[k],check=(j==0))
                    require(outputs.setdefault((i,targets[k]),first)==first,'identical route drift')
                    if j>=6:elapsed[round_id,j-6,k]=duration
        array[str(p)]=elapsed
        times[p]=stats(elapsed.mean(0),rng)
        print(p,times[p])
    path=out/'private_ms.npz'
    with path.open('xb') as f:np.savez(f,**array)
    write(out/'first_token.json',dict(seed=500582,methods=NAMES,by_length=times,requests_per_policy=512,
           device=torch.cuda.get_device_name(),torch=str(torch.__version__),reference_sha256=sha256(EV/'evaluation.json'),
           program_sha256=sha256(__file__),times_sha256=sha256(path),all_routes_and_cache_checked=True,
           protocol='Batch 1. Token IDs already on GPU to greedy first token on host including prompt routing, route binding and prefill. All weights resident FP16 SDPA, FixedRouteSession with fresh KV. 64 prompts per length x 2 rounds. 6 extra warmup per round per length. Randomized within-prompt order. 5000 paired draws per length.'))
if __name__=='__main__':main()

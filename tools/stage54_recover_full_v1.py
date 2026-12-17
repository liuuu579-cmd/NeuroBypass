"""Full historical task replay for the two frozen, matched Stage54 OPT K20 adapters."""
from stage54_recover_expand_v1 import *
PILOT=ROOT/'runs/stage54_recover_expand_20261218_01'
WIKI='wikitext_conditional'
N=5
@torch.no_grad()
def worker(rank,out,protocol):
    cpu=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[rank*10:rank*10+10]
    pin_threads(cpu);torch.set_num_threads(4);torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    model=load_model()
    router=student(DIRS['trio'])
    masks=[r['skips'] for r in read(BANK)['routes']]
    slots={}
    for arm in ARMS:
        bank=DepthSlots(5120,20,rank=8,alpha=16,seed=SEED).cuda()
        state=torch.load(TRAIN/f'private_{arm}.pt',map_location='cpu',weights_only=True)
        assert state['metadata']==dict(arm=arm,protocol=protocol['train']['protocol'])
        bank.load_state_dict(state['state_dict'],strict=True)
        slots[arm]=bank.eval().requires_grad_(False).slots
    attach(model,bank)
    old=np.load(EV/'private_decisions.npz',allow_pickle=False)['historical'][:,1]
    pilot={}
    for j in range(2):
        src=PILOT/f'private_mc_{j}.jsonl'
        assert sha256(src)==read(PILOT/f'mc_{j}.json')['scores']
        for r in map(json.loads,src.open()):
            pilot[r['i']]=r
    path=out/f'private_full_{rank}.jsonl'
    t=time.monotonic();n=checked=0
    with path.open('x') as f:
        for i,line in enumerate(INPUT.open()):
            if i%N!=rank:continue
            r=json.loads(line)
            action=int(router.route(prompt_embeddings(model,torch.tensor([r['route_ids']],device='cuda'))))
            assert action==old[i] and r['task'] in (*TASKS,WIKI)
            def measure(arm,j):
                bank.slots=slots[arm]
                with routed(model,bank,masks[j],adapters=True):return mc_metrics(model,r)[0]
            a=measure('static',1)
            b=measure('trio',1)
            c=b if action==1 else measure('trio',action)
            if i in pilot:
                prev=pilot[i]
                assert [a,b,c]==[prev['static'][0],prev['trio']['1'][0],prev['trio'][str(action)][0]]
                checked+=1
            f.write(json.dumps([i,action,a,b,c],allow_nan=False)+'\n')
            n+=1
            if n%250==0:print(rank,n,round(time.monotonic()-t),flush=True)
    write(out/f'full_{rank}.json',dict(n=n,checked=checked,sha256=sha256(path)))
def main():
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    assert len(os.sched_getaffinity(0))==53 and int(os.environ['NEUROBYPASS_GPU_COUNT'])==N
    done=read(TRAIN/'done.json')
    assert done['protocol']==sha256(TRAIN/'protocol.json') and read(PILOT/'status.json')['exit_code']==0
    for arm in ARMS:
        assert done[arm]==sha256(TRAIN/f'{arm}.json')
        assert read(TRAIN/f'{arm}.json')['weights']==sha256(TRAIN/f'private_{arm}.pt')
    cfg=read(TEST/'protocol.json')
    for f in [INPUT,BANK,*MODEL.glob('pytorch_model-*.bin')]:assert sha256(f)==cfg['hashes'][str(f)]
    decisions=sha256(EV/'private_decisions.npz')
    assert decisions==read(EV/'evaluation.json')['decisions_sha256']
    protocol=dict(train=done,program=sha256(Path(__file__)),decisions=decisions,
                  scorer=sha256(ROOT/'tools/stage54_recover_expand_v1.py'),inputs=sha256(INPUT))
    write(out/'protocol.json',protocol)
    torch.multiprocessing.spawn(worker,args=(out,protocol),nprocs=N)
    meta=[read(out/f'full_{r}.json') for r in range(N)]
    assert sum(x['checked'] for x in meta)==768 and sum(x['n'] for x in meta)==13893
    write(out/'done.json',dict(protocol=sha256(out/'protocol.json'),workers=meta))
if __name__=='__main__':main()

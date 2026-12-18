"""Post hoc full path 1 control. Match path 0 batching and diagnose numerical variation."""
from stage57_eval_v1 import *
OLD=ROOT/'runs/stage57_comp_20261218_01'
@torch.inference_mode()
def cross(rank,world,out,fit):
    init(rank,world,out)
    model=load_model()
    rows,cfg=inputs()
    masks,default,sm=policy(fit)
    assert default==0 and world==3
    orig=OLD/f'private_scores_{rank}.jsonl'
    assert sha(orig)==read(OLD/f'worker_{rank}.json')['scores']
    stored={i:(v,j,a,b) for i,v,j,a,b in map(json.loads,orig.open())}
    indices=list(range(rank,len(rows),world))
    picks=choose(rows,indices,model,sm,default)
    assert all(picks[i]==stored[i][:2] and picks[i][1] in (0,1) for i in indices)
    jobs=[(i,a) for i in indices for a in range(len(rows[i]['seq']))]
    jobs.sort(key=lambda ij:len(rows[ij[0]]['seq'][ij[1]]))
    result={i:[None]*len(rows[i]['seq']) for i in indices}
    check=next(i for i,a in jobs if rows[i]['task']=='piqa' and picks[i][1]==1)
    with active(model,masks[1]):
        t0=time.monotonic()
        k=0;progress=0
        while k<len(jobs):
            stop=k+1
            while stop<len(jobs) and stop-k<128:
                i,a=jobs[stop]
                if len(rows[i]['seq'][a])*(stop-k+1)>4096:break
                stop+=1
            batch=jobs[k:stop]
            y=batch_scores(model,rows,batch)
            assert np.isfinite(y).all()
            for (i,a),v in zip(batch,y,strict=True):result[i][a]=v
            k=stop
            if k//5000>progress:
                progress=k//5000;print(rank,k,len(jobs),round(time.monotonic()-t0),flush=True)
        flips=[]
        for i in indices:
            if picks[i][1]==1 and prediction(rows[i],stored[i][3])!=prediction(rows[i],result[i]):flips.append(i)
        extra={i:[single(model,rows[i],a) for a in range(len(result[i]))] for i in sorted(set(flips+[check]))}
    f=out/f'private_cross_{rank}.jsonl'
    with f.open('x') as stream:
        for i in indices:stream.write(json.dumps([i,result[i],extra.get(i)],allow_nan=False)+'\n')
    def margin(x):
        return float(x[0]-x[1])
    write(out/f'cross_{rank}.json',dict(scores=sha(f),origin=sha(orig),script=sha(__file__),flips=len(flips),
        piqa_margin=dict(partial=margin(stored[check][3]),full=margin(result[check]),single=margin(extra[check]))))
if __name__=='__main__':launch(cross,Path(sys.argv[1]).resolve())

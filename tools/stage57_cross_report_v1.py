"""Two active paths on every question with identical microbatches. Exploratory only."""
from stage57_cross_v1 import *
from stage57_report_v1 import gather
def main(fit,folder,path):
    assert read(folder/'status.json')['exit_code']==0
    rows,cfg=inputs()
    prior,_=gather(OLD,rows,fit,0)
    other={};audit=[]
    for rank in range(3):
        meta=read(folder/f'cross_{rank}.json')
        raw=folder/f'private_cross_{rank}.jsonl'
        assert meta['script']==sha(ROOT/'tools/stage57_cross_v1.py') and sha(raw)==meta['scores']
        assert meta['origin']==sha(OLD/f'private_scores_{rank}.jsonl')
        for i,r,extra in map(json.loads,raw.open()):
            assert i%3==rank and i not in other and np.isfinite(r).all()
            other[i]=prediction(rows[i],r)
        audit.append(meta)
    assert len(other)==len(rows)
    rng=np.random.default_rng(570582)
    totals=np.zeros((5001,4))
    stats={};flips=0
    for t,n in TASKS.items():
        ix=[i for i,r in enumerate(rows) if r['task']==t]
        m=np.asarray([[int(prior[i][0]==rows[i]['gold']),int(other[i]==rows[i]['gold']),prior[i][-1]] for i in ix])
        alt=np.array([prior[i][1] for i in ix])
        flips+=sum(j==1 and alt[b]!=other[i] for b,(i,j) in enumerate(zip(ix,m[:,2])))
        states,count=np.unique(m,axis=0,return_counts=True)
        w=np.vstack([count,rng.multinomial(n,count/n,size=5000)])/n
        a,b,f=states.T
        s0,s1,rate,actual=(w@np.column_stack([a,b,f,np.where(f,b,a)])).T
        shuffled=s0*(1-rate)+s1*rate
        z=np.column_stack([s0,s1,actual,shuffled])*100
        totals+=z/len(TASKS)
        stats[t]=dict(path0=z[0,0],path1=z[0,1],dynamic=z[0,2],shuffle=z[0,3],fraction1=rate[0])
    assert sum(b['flips'] for b in audit)==flips
    gain=totals[:,2,None]-totals[:,[0,1,3]]
    result=dict(tasks=stats,macro=dict(zip(['path0','path1','dynamic','shuffle'],totals[0].tolist())),
      gains_pp={k:dict(point=col[0],ci95=np.quantile(col[1:],[.025,.975]).tolist())
                for k,col in zip(['vs_default','vs_alternative','vs_shuffle'],gain.T)},
      audit=audit,switched_answer_differences=int(flips),source=sha(__file__),program=sha(ROOT/'tools/stage57_cross_v1.py'))
    write(path,result)
    print(result['macro'],result['gains_pp'],flips)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

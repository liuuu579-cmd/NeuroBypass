"""Post hoc attribution of unanimous switches, conditional on the observed C4 corpus."""
from stage49_consensus_v1 import ROOT,load,read,sha,np,Path,check,fmt,vote,json,argparse
from stage47_bank_report_v1 import verify,TASKS,WIKI,metric_value,score_fields
from stage47_complete_bank_v1 import BANK

def main():
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('new',type=Path)
    args=p.parse_args()
    reports=ROOT/'analysis'
    r=read(reports/'stage49_consensus_20261217.json')
    c,y,l,_=load(args.new)
    routes=read(BANK)['routes']
    check(sha(BANK)==read(args.new/'protocol.json')['bank_sha256'],'bank')
    a=vote(c,3)
    items={}
    rng=np.random.default_rng(490580)
    columns=np.array(sorted(set(a)-{1}))
    gaps=y.mean(axis=2)
    for j in columns:
        m=a==j
        base=set(routes[1]['skips'])
        skip=set(routes[j]['skips'])
        changes=gaps[:,:,1]-gaps[:,:,j]
        items[int(j)]=dict(documents=int(m.sum()),restore=sorted(base-skip),skip=sorted(skip-base),
                           lower_kl=int((changes[0,m]>0).sum()),higher_kl=int((changes[0,m]<0).sum()),
                           selected_kl_delta=float(changes[0,m].mean()),mc={},by_votes={})
        for v in [1,2,3]:
            selected=(c==j).sum(1)==v
            items[int(j)]['by_votes'][v]=dict(n=int(selected.sum()),mean_delta=float(changes[0,selected].mean()))
    for k,name in enumerate(['kl','nll']):
        delta=(gaps[k,:,1,None]-gaps[k][:,columns])*(a[:,None]==columns)
        samples=sum(delta[rng.choice(np.flatnonzero(l==p),(5000,384))].mean(1)/4 for p in np.unique(l))
        check(abs(delta.sum(1).mean()-r['fresh']['unanimous'][name+'_all128']['pooled']['vs800']['estimate'])<1e-10,'total')
        for i,j in enumerate(columns):
            items[int(j)][name]=dict(estimate=float(delta[:,i].mean()),ci95=np.quantile(samples[:,i],[.025,.975]).tolist())
    records,known,c,_,_=verify(args.old,'complete')
    b=vote(c,3)
    for j in sorted(set(b)-{1}-set(items)):
        base=set(routes[1]['skips'])
        skip=set(routes[j]['skips'])
        items[int(j)]=dict(documents=0,restore=sorted(base-skip),skip=sorted(skip-base),mc={})
    for t in TASKS:
        if t==WIKI:
            continue
        for j,item in items.items():
            ids=[i for i,x in enumerate(records) if x['task']==t and b[i]==j]
            z=np.array([[metric_value(dict(task=t,**score_fields(records[i],known[i][q]))) for q in [1,j]] for i in ids],int).reshape(-1,2)
            item['mc'][t]=dict(n=len(ids),rescued=int((z[:,1]>z[:,0]).sum()),lost=int((z[:,1]<z[:,0]).sum()))
        for key in ['rescued','lost']:
            check(sum(item['mc'][t][key] for item in items.values())==r['historical']['tasks'][t]['unanimous'][key],'MC balance')
    print(json.dumps(items,indent=2))
    with (reports/'stage49_attribution_20261217.json').open('x') as stream:
        json.dump(dict(analysis_sha256=sha(Path(__file__)),parent_sha256=sha(reports/'stage49_consensus_20261217.json'),
                       scope='Post hoc. Per-route contributions averaged over all documents. Positive favors switching.',
                       bootstrap_seed=490580,bootstrap_replicates=5000,routes=items),stream,indent=2,allow_nan=False)

if __name__=='__main__':
    main()

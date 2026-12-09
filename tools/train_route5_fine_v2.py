"""Stage41: matched coarse/fine action comparison, oracle and confidence cascade.

Finite CPU development experiment. New seven-route labels; historical pooled
full-token features. Per-K direct loss/tie/gain heads against K12. Calibration
rechecks TRAIN-OOF-frozen policies; no holdout loading or threshold retuning.
"""
import os
for _n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_n]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from route5_direct_pair_router_v1 import (representation, transform, fit_direct,
    head_probabilities, expected_delta, STRENGTHS)
from route5_accuracy_labels_v2 import load, require, jsonl
from full_context_experiment_v1 import read_lines, write
from stage1_benchmark_v2 import sha256, stamp

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'runs/stage36_expansion_20261207_01_training'
FEATURES=ROOT/'runs/stage38_direct_pair_20261208_01'
KS=np.array([12,14,16,18,20,22,24])
ACTIONS={'coarse4':[0,2,4,6],'fine7':list(range(7))}
LAMBDAS=(0.,.01,.02,.04,.08,.16,.32,.64,1.28,2.56)
SEED=579
OVERHEAD=.0009


def metrics(y,c,choice,extra=0.):
    choice=np.asarray(choice,dtype=int); idx=np.arange(len(y))
    total=float(c[idx,choice].sum()+extra*len(y)); baseline=float(c[:,0].sum())
    return {'records':len(y),'accuracy':float(y[idx,choice].mean()),
        'correct':int(y[idx,choice].sum()),'delta_correct':int((y[idx,choice]-y[:,0]).sum()),
        'delta_pp':float(100*(y[idx,choice]-y[:,0]).mean()),'mean_k':float(KS[choice].mean()),
        'route_counts':{str(k):int(np.sum(KS[choice]==k)) for k in KS},
        'cost_proxy_seconds':total,'baseline_proxy_seconds':baseline,
        'proxy_saving_fraction':1-total/baseline,'assumed_router_seconds_per_question':extra}


def exact_oracle(y,c,actions,tolerance):
    """Exact finite-sample binary-accuracy cost optimum, knowing all labels."""
    y=np.asarray(y); c=np.asarray(c); a=np.asarray(actions)
    n=len(y); rows=np.arange(n); yy=y[:,a]; cc=c[:,a]
    cheapest=cc.argmin(1); target=int(y[:,0].sum())-int(np.floor(n*tolerance+1e-9))
    now=int(yy[rows,cheapest].sum()); required=max(0,target-now)
    correct_cost=np.where(yy==1,cc,np.inf); best_correct=correct_cost.argmin(1)
    penalty=correct_cost[rows,best_correct]-cc[rows,cheapest]
    candidates=np.where((yy[rows,cheapest]==0)&np.isfinite(penalty))[0]
    require(len(candidates)>=required,'Oracle infeasible despite K12 inclusion')
    upgrades=candidates[np.argsort(penalty[candidates],kind='stable')[:required]]
    choice=cheapest.copy(); choice[upgrades]=best_correct[upgrades]
    result=metrics(y,c,a[choice]); require(result['correct']>=target,'Oracle accuracy constraint failed')
    return {'tolerance':tolerance,'target_correct':target,'label_aware_unattainable':True,**result}


def fit_mixture(y,c,actions,tolerance=.01):
    a=np.asarray(actions); accuracy=y[:,a].mean(0); cost=c[:,a].mean(0)
    result=linprog(cost,A_ub=-accuracy[None],b_ub=[-y[:,0].mean()+tolerance],
        A_eq=np.ones((1,len(a))),b_eq=[1.],bounds=(0,None),method='highs')
    require(result.success,'Constant mixture fit failed')
    weights=np.zeros(7); weights[a]=result.x
    return weights


def mixture_metrics(y,c,weights):
    return {'expected_accuracy':float(y.mean(0)@weights),
        'expected_delta_pp':float(100*(y.mean(0)@weights-y[:,0].mean())),
        'expected_proxy_seconds':float(c.sum(0)@weights),
        'expected_proxy_saving_fraction':float(1-c.sum(0)@weights/c[:,0].sum()),
        'weights':dict(zip(map(str,KS),weights.tolist())),'expectation_not_measured_random_execution':True}


def select_policy(scores,y,c,actions):
    work=(40-KS)/28.; a=np.array(actions); curve=[]; choices={}
    for lam in LAMBDAS:
        route=a[(scores[:,a]-lam*work[a]).argmax(1)]
        row={'lambda':lam,**metrics(y,c,route,OVERHEAD)}
        curve.append(row); choices[lam]=route
    eligible=[r for r in curve if r['delta_correct']>=-int(np.floor(.01*len(y)))
        and r['proxy_saving_fraction']>=.01]
    if eligible:
        best=min(eligible,key=lambda r:(r['cost_proxy_seconds'],r['lambda']))
        return {'kind':'router','lambda':best['lambda'],'actions':list(actions)},best,curve
    return {'kind':'static_fallback','index':0,'actions':list(actions)},metrics(y,c,np.zeros(len(y),int)),curve


def decisions(scores,policy):
    if policy['kind']=='static_fallback': return np.zeros(len(scores),int)
    a=np.asarray(policy['actions']); work=(40-KS)/28.
    return a[(scores[:,a]-policy['lambda']*work[a]).argmax(1)]


def confidence(rows,j):
    values=[]
    for row in rows:
        scores=np.sort(np.asarray(row['routes'][j]['primary_scores'],dtype=float))
        values.append(float(scores[-1]-scores[-2]))
    return np.asarray(values)


def cascade_metrics(y,c,gaps,j,threshold):
    fallback=gaps<threshold; choice=np.where(fallback,0,j)
    # The fast first pass is charged even when discarded. Fresh K12 recompute.
    value=metrics(y,c,choice)
    total=float(c[:,j].sum()+c[fallback,0].sum()+.0001*len(y))
    value.update(cost_proxy_seconds=total,proxy_saving_fraction=1-total/c[:,0].sum(),
        fallback_fraction=float(fallback.mean()),first_k=int(KS[j]),threshold=float(threshold),
        assumed_decision_seconds_per_question=.0001,
        all_discarded_first_passes_charged=True,not_prompt_only=True)
    return value


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labels-run',required=True,type=Path); ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    cpus=sorted(os.sched_getaffinity(0)); require(len(cpus)<=2,'CPU diagnostic limited to two cores')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    files=[Path(__file__)]+[ROOT/'tools'/n for n in ('route5_direct_pair_router_v1.py',
        'route5_light_router_v1.py','route5_accuracy_labels_v2.py','full_context_experiment_v1.py')]
    inputs=[args.labels_run/n for n in ('private_labels.jsonl','verification.json','bank.json')]
    inputs += [OLD/n for n in ('private_train_n6144_labels.jsonl','private_calibration_labels.jsonl','n6144/protocol.json')]
    inputs += [FEATURES/n for n in ('private_pooled_features.npy','feature_receipt.json',
        'private_six_pair_pca32_predictions.json','verification.json')]
    hashes={str(p):sha256(p) for p in files+inputs}
    verification=load(args.labels_run/'verification.json'); require(verification['passed'],'Labels not verified')
    require(sha256(args.labels_run/'private_labels.jsonl')==verification['labels_sha256'],'Label digest mismatch')
    bank=load(args.labels_run/'bank.json'); require(bank['usable_for_main'] and [r['k'] for r in bank['routes']]==KS.tolist(),'Invalid bank')
    old_train=read_lines(OLD/'private_train_n6144_labels.jsonl'); old_cal=read_lines(OLD/'private_calibration_labels.jsonl')
    parent=load(OLD/'n6144/protocol.json')
    for path,digest in parent['inputs_sha256'].items(): require(sha256(path)==digest,'Old labels changed')
    rows=read_lines(args.labels_run/'private_labels.jsonl')
    require(len(rows)==7680 and [r['global_id'] for r in rows]==[r['global_id'] for r in old_train+old_cal],'Label/feature identity ordering differs')
    train,cal=rows[:6144],rows[6144:]
    require(all(r['split']=='train' for r in train) and all(r['split']=='calibration' for r in cal),'Unexpected split')
    for key in ('global_id','router_input_sha256','content_sha256'):
        require(not {r[key] for r in train}&{r[key] for r in cal},'Cross-partition duplicate')
    receipt=load(FEATURES/'feature_receipt.json'); pred=load(FEATURES/'private_six_pair_pca32_predictions.json')
    require(receipt['passed'] and receipt['all_prompt_tokens_used'],'Incomplete prompt features')
    require(sha256(FEATURES/'private_pooled_features.npy')==receipt['pooled_sha256'],'Feature bytes changed')
    require(pred['train_ids']+pred['calibration_ids']==[r['global_id'] for r in rows],'Feature IDs mismatch')
    raw=np.load(FEATURES/'private_pooled_features.npy',mmap_mode='r')
    require(raw.shape==(7680,15361) and np.isfinite(raw).all(),'Invalid feature matrix')
    y=np.array([r['correct'] for r in rows]); c=np.array([r['cost_seconds'] for r in rows])
    require(y.shape==c.shape==(7680,7) and np.isin(y,[0,1]).all() and np.isfinite(c).all() and (c>0).all(),'Invalid targets')
    yt,yc=y[:6144],y[6144:]; ct,cc=c[:6144],c[6144:]
    write(out/'protocol.json',{'stage':41,'program':'fine_v2','source_input_sha256':hashes,
        'actions':ACTIONS,'model':'PCA32 plus six independent loss/tie/gain heads relative to K12',
        'folds':3,'seed':SEED,'strengths':STRENGTHS,'lambda_grid':LAMBDAS,
        'selection':'Per-head strength by TRAIN OOF delta MSE; one lambda per action set by OOF <=1pp loss and >=1% proxy saving.',
        'overhead_assumption_seconds':OVERHEAD,'calibration':'Locked recheck, previously consumed development split.',
        'cascade':'Secondary non-prompt-only diagnostic: unlabeled top1-top2 score gap, single fast pass then fresh K12 fallback. TRAIN-only threshold quantiles 0..1 in 101 steps, strict gap<threshold.',
        'static_mixture':'TRAIN-only linear-program mixture; report expected calibration performance, no per-question input.',
        'holdout_parsed_or_scored':False,'cpu_ids':cpus})
    diagnostics={}
    for name,rr,yy,cost in (('train',train,yt,ct),('calibration',cal,yc,cc)):
        static=[{'k':int(k),**metrics(yy,cost,np.full(len(yy),j))} for j,k in enumerate(KS)]
        oracle={a:[exact_oracle(yy,cost,indices,tol) for tol in (0.,.01)] for a,indices in ACTIONS.items()}
        contributions=[]
        for j in (1,3,5):
            additions=(yy[:,j]==1)&(yy[:,ACTIONS['coarse4']].max(1)==0)
            contributions.append({'k':int(KS[j]),'correct_when_all_coarse_wrong':int(additions.sum()),
                'gain_vs_k12':int(((yy[:,j]==1)&(yy[:,0]==0)).sum()),
                'loss_vs_k12':int(((yy[:,j]==0)&(yy[:,0]==1)).sum())})
        diagnostics[name]={'static':static,'oracles':oracle,'new_route_complementarity':contributions,
            'per_task':{task:{str(k):float(yy[np.array([r['task']==task for r in rr]),j].mean())
                for j,k in enumerate(KS)} for task in sorted({r['task'] for r in rr})}}
    write(out/'headroom.json',diagnostics)
    mixtures={}
    for name,a in ACTIONS.items():
        weights=fit_mixture(yt,ct,a)
        mixtures[name]={'train':mixture_metrics(yt,ct,weights),'calibration':mixture_metrics(yc,cc,weights)}
    folds=list(StratifiedKFold(3,shuffle=True,random_state=SEED).split(np.zeros(len(train)),[r['task'] for r in train]))
    oof={s:np.zeros((len(train),7)) for s in STRENGTHS}; cv={j:{s:[] for s in STRENGTHS} for j in range(1,7)}
    for fold,(fit,valid) in enumerate(folds):
        rep=representation(raw[fit],SEED+fold,32); zfit=transform(raw[fit],rep); zv=transform(raw[valid],rep)
        for j in range(1,7):
            delta=yt[:,j]-yt[:,0]
            for strength in STRENGTHS:
                w,status=fit_direct(zfit,delta[fit],strength)
                p=expected_delta(head_probabilities(zv,w)); oof[strength][valid,j]=p
                cv[j][strength].append(float(np.mean((p-delta[valid])**2)))
        stamp('stage41_fine_cv',fold=fold,heads=6)
        del rep,zfit,zv; gc.collect()
    strengths={j:min(STRENGTHS,key=lambda s:(np.mean(cv[j][s]),-s)) for j in range(1,7)}
    oofpred=np.column_stack([np.zeros(len(train))]+[oof[strengths[j]][:,j] for j in range(1,7)])
    policies={}; curves={}; selected_oof={}
    for name,a in ACTIONS.items(): policies[name],selected_oof[name],curves[name]=select_policy(oofpred,yt,ct,a)
    # Freeze OOF choices on disk before fitting/rechecking calibration.
    write(out/'frozen_policies.json',{'policies':policies,'strengths':strengths,'oof':selected_oof,'all_oof_curves':curves})
    rep=representation(raw[:6144],SEED,32); z=transform(raw[:6144],rep); zc=transform(raw[6144:],rep)
    calpred=np.zeros((len(cal),7)); fw=[]; fb=[]; float_errors=[]
    for j in range(1,7):
        w,status=fit_direct(z,yt[:,j]-yt[:,0],strengths[j])
        expected=expected_delta(head_probabilities(zc,w))
        weight=w[:-1].T@rep['weight']; bias=w[-1]+w[:-1].T@rep['bias']
        fw.append(torch.tensor(weight,dtype=torch.float32)); fb.append(torch.tensor(bias,dtype=torch.float32))
        logits=torch.nn.functional.linear(torch.tensor(np.array(raw[6144:]),dtype=torch.float32),fw[-1],fb[-1])
        replay=expected_delta(logits.softmax(-1)).numpy(); error=float(np.max(np.abs(replay-expected)))
        require(error<=5e-4,'Folded FP32 head drift'); calpred[:,j]=replay; float_errors.append(error)
    checkpoint=out/'private_fine_router.pth'
    with checkpoint.open('xb') as f:
        torch.save({'kind':'fine_direct','weight':torch.cat(fw),'bias':torch.cat(fb),'ks':KS.tolist(),
            'pooling_source_sha256':sha256(ROOT/'tools/route5_light_router_v1.py'),
            'bank_sha256':sha256(args.labels_run/'bank.json'),'source_input_sha256':hashes},f)
    arms={}
    for name,policy in policies.items():
        choice=decisions(calpred,policy)
        result=metrics(yc,cc,choice,OVERHEAD if policy['kind']=='router' else 0.)
        passed=(policy['kind']=='router' and result['delta_correct']>=-int(np.floor(.01*len(cal))) and result['proxy_saving_fraction']>=.01)
        arms[name]={'policy':policy,'oof':selected_oof[name],'calibration':result,
            'proceed_to_development_timing':passed}
    cascade=[]
    for j in range(1,7):
        gt=confidence(train,j); gc_=confidence(cal,j)
        thresholds=np.unique(np.r_[0.,np.quantile(gt,np.linspace(0,1,101)),np.nextafter(gt.max(),np.inf)])
        curve=[cascade_metrics(yt,ct,gt,j,t) for t in thresholds]
        eligible=[r for r in curve if r['delta_correct']>=-int(np.floor(.01*len(train))) and r['proxy_saving_fraction']>=.01]
        selected=min(eligible,key=lambda r:(r['cost_proxy_seconds'],r['threshold'])) if eligible else None
        locked=cascade_metrics(yc,cc,gc_,j,selected['threshold']) if selected else None
        cascade.append({'first_k':int(KS[j]),'train':selected,'calibration':locked,
            'proceed_to_development_timing':bool(locked and locked['delta_correct']>=-int(np.floor(.01*len(cal))) and locked['proxy_saving_fraction']>=.01)})
    write(out/'private_predictions.json',{'train_ids':[r['global_id'] for r in train],
        'calibration_ids':[r['global_id'] for r in cal],'oof_delta':oofpred.tolist(),
        'calibration_delta':calpred.tolist()})
    summary={'passed':True,'arms':arms,'constant_mixtures':mixtures,'confidence_cascades':cascade,
        'cv_delta_mse':cv,'folded_fp32_max_error':max(float_errors),'checkpoint_sha256':sha256(checkpoint),
        'scope':'TRAIN OOF-selected policies on reused development calibration; proxy costs include assumed overhead only. No final speed or generalization claim.',
        'holdout_parsed_or_scored':False}
    write(out/'summary.json',summary)
    for p,d in hashes.items(): require(sha256(p)==d,'Immutable input/source changed')
    require(not torch.cuda.is_initialized(),'CPU trainer initialized CUDA')
    write(out/'verification.json',{'passed':True,'source_input_hashes_preserved':True,
        'full_prompt_features_verified':True,'fold_local_representation':True,
        'oof_frozen_before_calibration':True,'holdout_parsed_or_scored':False,'cpu_ids':cpus})
    stamp('stage41_fine_training_complete',arms=arms,cascades=cascade)


if __name__=='__main__': main()

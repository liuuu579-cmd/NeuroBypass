"""Score the original OPT K20 joint greedy mask under Stage53 metrics."""
from stage54_opt_scores_v1 import prompts,banks,load_model,torch,read,write,sha256,S53,ROOT,continuation_logits,token_metrics,np
from stage50_data_v1 import start,json
from stage47_complete_bank_v1 import OLD
@torch.inference_mode()
def main():
    out=start()
    rows,_=prompts()
    masks=banks()[20]
    greedy=sorted(read(OLD/'protocol.json')['global_path'][:20])
    assert len(set(greedy))==20
    labels=list(map(json.loads,(S53/'private_scores.jsonl').open()))
    model=load_model()
    values={}
    for i,r in enumerate(rows):
        x=torch.tensor([r['ids']],device='cuda')
        p=r['prompt_length']
        full=continuation_logits(model,x,p,[]).log_softmax(-1)
        def cost(mask):
            z=token_metrics(continuation_logits(model,x,p,mask),full,x[:,p:])
            return [float(v.reshape(4,32).mean(1).double().mean()) for v in z]
        assert i==r['sample']==labels[i]['sample']
        if i%256==0:
            assert np.allclose(cost(masks[0]),[np.mean(labels[i][key],0)[0] for key in ('kl','nll')],atol=1.e-6,rtol=0)
            print(i,flush=True)
        values[i]=cost(greedy)
    path=out/'private_greedy.json'
    write(path,values)
    write(out/'checks.json',dict(script=sha256(__file__),source=sha256(S53/'private_scores.jsonl'),
          mask=greedy,rows=len(values),scores=sha256(path)))
if __name__=='__main__':main()

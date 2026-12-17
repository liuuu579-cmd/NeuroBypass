"""Evaluate the two frozen Stage54 adapters, including rerouting the same weights."""
from stage54_recover_v1 import (SEED, ARMS, TEST, ROOT, MODEL, BANK, DIRS, DepthSlots, pin_threads,
    attach, routed, load_model, log_probs, prompt_embeddings, student, torch, np, read, require,
    write, sha256, os, json, time, Path)
from stage47_complete_bank_v1 import INPUT
from stage50_ttft_v1 import EV
from prompt_permutation_core_v1 import score_fields, metric_value

TRAIN = ROOT/'runs/stage54_recover_20261218_01'
TASKS = ('hellaswag', 'piqa', 'winogrande')
MC_SEED = 540580


def mc_indices():
    types = [json.loads(s)['task'] for s in INPUT.open()]
    rng = np.random.default_rng(MC_SEED)
    return sorted(i for name in TASKS for i in rng.choice(
        [i for i,t in enumerate(types) if t == name], 256, replace=False).tolist())


def c4_metrics(lp, teacher, x, p):
    kl = (teacher.exp()*(teacher-lp)).sum(-1).mean()
    nll = -lp.gather(-1, x[:,p:,None]).mean()
    acc = (lp.argmax(-1) == x[:,p:]).float().mean()
    scores = torch.stack([kl, nll, acc])
    require(torch.isfinite(scores).all(), 'C4 scores')
    return scores.tolist()


def mc_metrics(model, r):
    scores = []
    for ids, n in zip(r['sequence_ids'], r['target_lengths'], strict=True):
        x = torch.tensor([ids], device='cuda', dtype=torch.long)
        hidden = model.model(x[:, :-1], attention_mask=torch.ones_like(x[:, :-1]), use_cache=False).last_hidden_state
        lp = model.lm_head(hidden)[:, -n:].float().log_softmax(-1)
        scores.append(lp.gather(-1, x[:, -n:, None]).double().sum().item())
    require(np.isfinite(scores).all(), 'MC scores')
    return [metric_value(dict(task=r['task'], **score_fields(r, scores)))]


@torch.no_grad()
def worker(rank, out, cfg):
    cpu = list(map(int, os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[rank*10:rank*10+10]
    pin_threads(cpu)
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    model = load_model()
    router = student(DIRS['trio'])
    masks = [r['skips'] for r in read(BANK)['routes']]
    slots = {}
    # Keep the projection wrapper in place and switch the entire slot list atomically.
    for arm in ARMS:
        bank = DepthSlots(5120, 20, rank=8, alpha=16, seed=SEED).cuda()
        state = torch.load(TRAIN/f'private_{arm}.pt', map_location='cpu', weights_only=True)
        require(state['metadata'] == dict(arm=arm, protocol=cfg['train']['protocol']), 'adapter identity')
        bank.load_state_dict(state['state_dict'], strict=True)
        bank.eval().requires_grad_(False)
        slots[arm] = bank.slots
    attach(model, bank)
    mc_choices = np.load(EV/'private_decisions.npz', allow_pickle=False)['historical'][:,1]
    refs = {r['sample']:r for r in map(json.loads, (TEST/'private_scores.jsonl').open())}
    before = {a:{r['sample']:r for r in read(TRAIN/f'private_eval_{a}.json')} for a in ARMS}
    for phase in ('c4', 'mc'):
        started = time.monotonic()
        is_c4 = phase == 'c4'
        path = out/f'private_{phase}_{rank}.jsonl'
        rows = TEST/'private_inputs.jsonl' if is_c4 else INPUT
        selected = set((list(range(4096)) if is_c4 else cfg['mc_ids'])[rank::2])
        processed = 0
        with path.open('x') as stream:
            for i, line in enumerate(rows.open()):
                if i not in selected:
                    continue
                r = json.loads(line)
                if is_c4:
                    p = r['prompt_length']
                    prefix, label = r['ids'][:p], str(p)
                    expected = refs[i]['compact'][1]
                    require(r['sample'] == i, 'C4 order')
                else:
                    prefix, label = r['route_ids'], r['task']
                    expected = int(mc_choices[i])
                idx = int(router.route(prompt_embeddings(model, torch.tensor([prefix], device='cuda'))))
                require(idx == expected, 'frozen decision')
                if is_c4:
                    x = torch.tensor([r['ids']], device='cuda')
                    with routed(model, bank, [], adapters=False):
                        teacher = log_probs(model, x, p)

                def evaluate(which, route):
                    if which:
                        bank.slots = slots[which]
                    with routed(model, bank, masks[route], adapters=bool(which)):
                        if is_c4:
                            return c4_metrics(log_probs(model, x, p), teacher, x, p)
                        return mc_metrics(model, r)

                pre = {k:evaluate(None,k) for k in sorted({1,idx})}
                static = evaluate('static',1)
                trio = {k:evaluate('trio',k) for k in cfg['paths'][label]}
                if is_c4:
                    for k,v in pre.items():
                        ref = [np.mean(np.array(refs[i][m])[:, k]) for m in ('kl','nll')]
                        require(np.allclose(v[:2],ref,atol=1e-5,rtol=0), 'full replay')
                    for a,v in [('trio',trio[idx]), ('static',static)]:
                        if i in before[a]:
                            old = [np.mean(before[a][i]['after'][m]) for m in ('kl','nll','token_acc')]
                            require(np.allclose(v,old,atol=1e-5,rtol=0), 'pilot replay')
                stream.write(json.dumps(dict(i=i, label=label, route=idx, pre=pre, static=static, trio=trio),
                                        allow_nan=False)+'\n')
                processed += 1
                if processed % 128 == 0 or processed == len(selected):
                    stream.flush()
                    print(phase, rank, processed, len(selected), round(time.monotonic()-started,2), flush=True)
        require(processed == len(selected), 'coverage')
        write(out/f'{phase}_{rank}.json', dict(count=processed, scores=sha256(path), cpu_ids=cpu))


def main():
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    require(len(os.sched_getaffinity(0)) == 21 and os.environ['NEUROBYPASS_GPU_COUNT'] == '2', 'quota')
    done = read(TRAIN/'done.json')
    require(read(TRAIN/'status.json')['exit_code'] == 0 and done['protocol'] == sha256(TRAIN/'protocol.json'), 'run')
    for a in ARMS:
        rec = read(TRAIN/f'{a}.json')
        require(done[a] == sha256(TRAIN/f'{a}.json') and rec['weights'] == sha256(TRAIN/f'private_{a}.pt')
                and rec['scores'] == sha256(TRAIN/f'private_eval_{a}.json'), 'trained weights')
    pro = read(TEST/'protocol.json')
    test = read(TRAIN/'protocol.json')['stage53']
    require(test['protocol'] == sha256(TEST/'protocol.json') and test['scores'] == sha256(TEST/'private_scores.jsonl')
            and pro['prompts'] == sha256(TEST/'private_inputs.jsonl'), 'C4')
    for f in [INPUT, BANK, *MODEL.glob('pytorch_model-*.bin')]:
        print('checking', f.name, flush=True)
        require(sha256(f) == pro['hashes'][str(f)], 'inputs or model')
    choices = EV/'private_decisions.npz'
    require(sha256(choices) == read(EV/'evaluation.json')['decisions_sha256'], 'frozen MC choices')
    mc = np.load(choices, allow_pickle=False)['historical'][:,1]
    ids = mc_indices()
    paths = {}
    for r in map(json.loads, (TEST/'private_scores.jsonl').open()):
        paths.setdefault(str(r['prompt_length']), {1}).add(r['compact'][1])
    for i,line in enumerate(INPUT.open()):
        if i in ids:
            paths.setdefault(json.loads(line)['task'], {1}).add(int(mc[i]))
    cfg = dict(train=done, script=sha256(Path(__file__)), mc_ids=ids, mc_seed=MC_SEED,
               paths={k:sorted(v) for k,v in paths.items()}, decisions=sha256(choices))
    write(out/'protocol.json', cfg)
    torch.multiprocessing.spawn(worker, args=(out,cfg), nprocs=2)
    write(out/'done.json', {f.stem:sha256(f) for f in out.glob('*.json') if f.stem in
          ['protocol','c4_0','c4_1','mc_0','mc_1']})


if __name__ == '__main__':
    main()

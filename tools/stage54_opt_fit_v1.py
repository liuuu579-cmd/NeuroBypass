"""Distill three K-specific teachers using only the Stage50 prompts. Keep OPT frozen."""
from stage54_opt_scores_v1 import (ROOT, S19, S20, S53, BANKS, KS, NEW, data, prompts,
                                   read, write, require, sha256, Path, torch, np, json)
from stage48_frozen_c4_v1 import OLD, SNAPSHOT_SHA, SEEDS, load_choice
from stage50_fit_v1 import Compact, targets, DATA, N, DEV, LENS, SEED, EPOCHS, BS, F
from stage50_data_v1 import setup, start
import time
import sys


def provenance(k):
    path = OLD / 'preservation_before.json'
    require(sha256(path) == SNAPSHOT_SHA, 'manifest')
    manifest = read(path)
    metadata = [S19 / f'k{k}_b08_prompt_s{s}_fit.json' for s in SEEDS]
    for src in [S19 / 'private_costs.json', S19 / 'protocol.json', S20 / 'protocol.json',
                S20 / 'static_controls.json', BANKS[k], *metadata]:
        require(sha256(src) == manifest[str(src)], 'source ' + src.name)
    checkpoints = [read(f)['best'] for f in metadata]
    for rec in checkpoints:
        require(sha256(rec['path']) == rec['sha256'], 'teacher')
    return checkpoints


def controls(folder, k):
    require(k in KS, 'K')
    done = read(folder / 'done.json')
    require(read(folder / 'status.json')['exit_code'] == 0 and done['passed'] and done['preserved'], 'scores')
    if k == 20:
        meta = read(S20 / 'static_controls.json')
        require(meta['training_only'] and meta['train_documents'] == 800 and meta['best_route'] == 1, 'K20')
        return meta
    _, train = data()
    old = set(read(S19 / 'protocol.json')['train_ids'])
    require(old <= set(train) and len(old) == 256, 'subset')
    by_id = {}
    for rank, worker in enumerate(done['workers']):
        src = folder / f'private_train_{rank}.jsonl'
        require(worker['passed'] and sha256(src) == worker['train'], 'train hash')
        for i, (sample, metrics) in zip(train[rank::3], map(json.loads, src.open()), strict=True):
            require(i == sample and i not in by_id, 'id')
            by_id[i] = metrics[str(k)]
    a = np.asarray([by_id[i] for i in train])
    require(a.shape == (800, 8) and np.isfinite(a).all() and np.min(a) > 0, 'values')
    require(np.argmin(np.mean([by_id[i] for i in old], axis=0)) == 0, 'TRAIN256')
    return dict(best_route=int(a.mean(0).argmin()), training_mean_kl=a.mean(0).tolist(),
                train_documents=len(a), training_only=True)


def pick(votes, default):
    return torch.where((votes == votes[:, :1]).all(1), votes[:, 0], default)


@torch.no_grad()
def supervise(emb, teachers, default):
    meta = read(DATA / 'distill.json')
    source = DATA / 'private_distill.pt'
    require(read(DATA / 'status.json')['exit_code'] == 0 and sha256(source) == meta['cache_sha256'], 'source')
    inputs = torch.load(source, map_location='cuda', weights_only=True)
    groups = {}
    for p, (x, _, _) in inputs.items():
        require(x.shape == (N + DEV, p), 'train data')
        y = []
        for b in x.split(min(128, 8192 // p)):
            z = emb(b)
            y.append(torch.stack([teacher(z) for teacher in teachers], 1))
        labels = torch.cat(y)
        require(labels.shape == (N + DEV, 3, 8) and torch.isfinite(labels).all(), 'labels')
        soft, hard = targets(labels, 3)
        choices = pick(hard, default)
        groups[p] = (x, soft, hard, choices)
        print('TRAIN ROUTES', p, torch.bincount(choices, minlength=8).tolist())
    require(sorted(groups) == LENS, 'lengths')
    return groups


def fit(emb, teachers, default, out):
    groups = supervise(emb, teachers, default)
    torch.manual_seed(SEED)
    model = Compact(3).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=.002, epochs=EPOCHS, steps_per_epoch=N * len(LENS) // BS, pct_start=.12)
    rng = np.random.default_rng(SEED)
    history = []
    started = time.monotonic()
    best = -1
    gold = torch.cat([groups[p][3][N:] for p in LENS])

    @torch.no_grad()
    def validation():
        model.eval()
        logits = torch.cat([model(emb(b)) for p in LENS for b in groups[p][0][N:].split(BS)])
        return pick(logits.argmax(-1), default)

    for epoch in range(EPOCHS):
        model.train()
        batches = [(p, ix) for p in LENS for ix in torch.randperm(N, device='cuda').split(BS)]
        rng.shuffle(batches)
        total = torch.zeros((), device='cuda')
        for p, ix in batches:
            x, target, hard, _ = groups[p]
            opt.zero_grad(set_to_none=True)
            pred = model(emb(x[ix]))
            label = target[ix]
            kd = -(label.mul(3).softmax(-1) * F.log_softmax(pred * 3, -1)).sum(-1).mean()
            ce = F.cross_entropy(pred.reshape(-1, 8) * 4, hard[ix].reshape(-1))
            loss = F.smooth_l1_loss(pred, label, beta=.25) + kd * .5 + ce * .1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            scheduler.step()
            total += loss.detach()
        pred = validation()
        correct = pred == gold
        tp = int((correct & (gold != default)).sum())
        ns, nt = int((pred != default).sum()), int((gold != default).sum())
        f1 = 2 * tp / (ns + nt) if ns + nt else None
        agree = float(correct.float().mean())
        record = dict(epoch=epoch+1, loss=float(total / len(batches)),
                      selection=(agree + (1 if f1 is None else f1)) / 2,
                      switch_f1=f1, agreement=agree, switches=ns, teacher_switches=nt)
        history.append(record)
        if record['selection'] > best:
            best = record['selection']
            chosen = record
            valid = pred.clone()
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(record, round(time.monotonic() - started, 1))
    model.load_state_dict(state)
    require(torch.equal(valid, validation()), 'replay')
    with (out / 'private_compact.pt').open('xb') as stream:
        torch.save(dict(g=3, state=state, default=default), stream)
    return model, chosen, history


@torch.inference_mode()
def freeze(emb, teachers, model, path):
    rows, selected = prompts()
    with path.open('x') as f:
        for i in selected:
            r = rows[i]
            prompt = torch.tensor([r['ids'][:r['prompt_length']]], device='cuda')
            z = emb(prompt)
            votes = [int(teacher(z).argmin(-1).item()) for teacher in teachers]
            tiny = model(z).argmax(-1)[0].tolist()
            f.write(json.dumps(dict(sample=i, prompt_sha256=r['prompt_sha256'],
                                    choices=votes, votes=tiny)) + '\n')


def main(k, folder):
    out = start()
    require(k in NEW, 'new K')
    checkpoints = provenance(k)
    fixed = controls(folder, k)
    print('control', fixed)
    emb, _ = setup()
    teachers = [load_choice(rec['path'], 'cuda') for rec in checkpoints]
    model, chosen, history = fit(emb, teachers, fixed['best_route'], out)
    path = out / 'private_routes.jsonl'
    freeze(emb, teachers, model, path)
    require(checkpoints == provenance(k), 'checkpoint drift')
    write(out / 'fit.json', dict(k=k, models=3, width=model.w, seed=SEED, train=N*8, dev=DEV*8,
          n_params=sum(q.numel() for q in model.parameters()), history=history, best=chosen,
          criterion='Mean agreement and exact switch F1. Both constant on default scores one.',
          control=fixed, teachers=checkpoints, decisions_sha256=sha256(path),
          script_sha256=sha256(__file__), teacher_meta_sha256=sha256(DATA / 'distill.json'),
          checkpoint_sha256=sha256(out / 'private_compact.pt')))


if __name__ == '__main__':
    main(int(sys.argv[1]), Path(sys.argv[2]))

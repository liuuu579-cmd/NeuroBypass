"""Paired one-pass recovery pilot. No checkpoint selection or fitting on Stage53."""
from stage50_data_v1 import ROOT, MODEL, BANK, S28, Records, require, read, write, sha256
from stage47_complete_bank_v1 import REF
from stage50_eval_v1 import DIRS, student
from stage51_evo_v1 import load_model
from horizontal_quality_v3 import pin_threads
from depth_slot_recovery_core_v1 import DepthSlots, attach, log_probs, routed, objective, save_adapter
from full_context_core_v1 import prompt_embeddings
from recovery_optimizer_v3 import matched_step
import torch
import numpy as np
from pathlib import Path
from collections import Counter
import os, time, math, json

TEST = ROOT/'runs/stage53_frozen_20261217_01'
SEED = 579
ARMS = ('static', 'trio')


def worker(rank, out, train, test):
    cpus = list(map(int, os.environ['NEUROBYPASS_CPU_IDS'].split(',')))[10*rank:10*rank+10]
    pin_threads(cpus)
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    arm = ARMS[rank]
    started = time.monotonic()
    model = load_model()
    router = student(DIRS['trio']) if rank else None
    masks = [r['skips'] for r in read(BANK)['routes']]
    bank = DepthSlots(5120, 20, rank=8, alpha=16, seed=SEED).cuda()
    bank.checkpoint_blocks = False
    attach(model, bank)
    require(bank.trainable_parameters == 3276800, 'capacity')
    data = Records(Path(read(S28/'protocol.json')['data_run']))
    opt = torch.optim.AdamW(bank.parameters(), lr=5e-5, weight_decay=0.0)
    scaler = torch.amp.GradScaler('cuda', init_scale=128)
    choices = Counter()
    history = []

    @torch.no_grad()
    def inputs(ids, p):
        prompt = torch.tensor(ids[:p], dtype=torch.long, device='cuda')[None]
        idx = int(router.route(prompt_embeddings(model, prompt))) if rank else 1
        require(0 <= idx < 8, 'route')
        x = torch.tensor(ids, dtype=torch.long, device='cuda')[None]
        with routed(model, bank, [], adapters=False):
            teacher = log_probs(model, x, p)
        return x, p, teacher, idx

    for step in range(1, 101):
        batch = [inputs(*data[i]) for i in train[(step-1)*8:step*8]]
        choices.update(v[3] for v in batch)
        scale = step/5 if step <= 5 else .5*(1+math.cos(math.pi*(step-5)/95))
        opt.param_groups[0]['lr'] = 5e-5*scale

        def backward(s):
            losses = []
            for x, p, teacher, idx in batch:
                with routed(model, bank, masks[idx]):
                    loss, ce, kl = objective(log_probs(model, x, p), teacher, x[:, p:])
                    require(torch.isfinite(loss).item(), 'training')
                    s.scale(loss/8).backward()
                    losses.append(float(loss.detach()))
            return float(np.mean(losses))

        loss, norm, retries = matched_step(bank, opt, scaler, backward)
        history.append(dict(step=step, loss=loss, norm=norm, retries=retries))
        if step == 1 or step % 10 == 0:
            print(arm, history[-1], 'elapsed', round(time.monotonic()-started), flush=True)
        del batch
    require(all(p.grad is None for p in model.parameters()), 'base gradients')
    require({int(v['step']) for v in opt.state.values()} == {100}, 'optimizer')
    adapter = out/f'private_{arm}.pt'
    save_adapter(adapter, bank, dict(arm=arm, protocol=sha256(out/'protocol.json')))
    write(out/f'private_train_{arm}.json', history)
    records = []
    with torch.no_grad():
        frozen = {r['sample']: r for r in map(json.loads, (TEST/'private_scores.jsonl').open())}
        for r in map(json.loads, (TEST/'private_inputs.jsonl').open()):
            i = r['sample']
            if i not in test:
                continue
            old = frozen[i]
            x, p, teacher, idx = inputs(r['ids'], r['prompt_length'])
            require(idx == (old['compact'][1] if rank else 1), 'route replay')
            row = dict(sample=i, prompt=p, route=idx)
            for state in ('before', 'after'):
                with routed(model, bank, masks[idx], adapters=state == 'after'):
                    logp = log_probs(model, x, p)
                kl = (teacher.exp()*(teacher-logp)).sum(-1)
                nll = -logp.gather(-1, x[:, p:, None]).squeeze(-1)
                acc = (logp.argmax(-1) == x[:, p:]).float()
                row[state] = {k: v.reshape(4, 32).mean(-1).tolist()
                              for k, v in [('kl', kl), ('nll', nll), ('token_acc', acc)]}
            err = max(float(np.max(abs(np.array(row['before'][k])-np.array(old[k])[:, idx])))
                      for k in ('kl', 'nll'))
            row['replay_error'] = err
            records.append(row)
            if len(records) % 64 == 0:
                print(arm, 'evaluation', len(records), 'elapsed', round(time.monotonic()-started), flush=True)
    path = out/f'private_eval_{arm}.json'
    write(path, records)
    require(len(records) == len(test) and max(r['replay_error'] for r in records) < 1e-5, 'coverage or replay')
    write(out/f'{arm}.json', dict(weights=sha256(adapter), scores=sha256(path), train_routes=dict(choices),
          retries=sum(r['retries'] for r in history), cpu_ids=cpus, seconds=time.monotonic()-started,
          max_error=max(r['replay_error'] for r in records), peak_bytes=torch.cuda.max_memory_allocated()))


def main():
    out = Path(os.environ['NEUROBYPASS_RUN_DIR'])
    require(len(os.sched_getaffinity(0)) == 21 and os.environ['NEUROBYPASS_GPU_COUNT'] == '2', 'quota')
    done = read(TEST/'done.json')
    pro = read(TEST/'protocol.json')
    require(done['passed'] and done['protocol'] == sha256(TEST/'protocol.json')
            and done['scores'] == sha256(TEST/'private_scores.jsonl')
            and pro['prompts'] == sha256(TEST/'private_inputs.jsonl'), 'Stage53')
    require(read(REF/'static_controls.json')['best_route'] == 1
            and read(REF/'candidate_bank.json') == read(BANK), 'static')
    for f in [BANK, *MODEL.glob('pytorch_model-*.bin')]:
        print('checking', f.name, flush=True)
        require(sha256(f) == pro['hashes'][str(f)], 'source')
    data = Records(Path(read(S28/'protocol.json')['data_run']))
    train = [r['sample'] for r in data.rows if r['split'] == 'train']
    require(len(train) == 800 and set(train) == set(read(REF/'protocol.json')['train_ids']), 'train ids')
    np.random.default_rng(SEED).shuffle(train)
    groups = {p: [] for p in (64, 128, 256, 512)}
    for r in map(json.loads, (TEST/'private_inputs.jsonl').open()):
        g = groups[r['prompt_length']]
        if len(g) < 64:
            g.append(r['sample'])
    test = sorted(i for g in groups.values() for i in g)
    require(len(set(test)) == 256, 'evaluation ids')
    write(out/'protocol.json', dict(seed=SEED, train=train, test=test, arms=ARMS, stage53=done,
          rank=8, alpha=16, steps=100, batch=8, objective='CE+KL(full||pruned)', script=sha256(Path(__file__)),
          data=sha256(data.directory/'data_manifest.json'), frozen=pro['compact'][1], torch=str(torch.__version__)))
    torch.multiprocessing.spawn(worker, args=(out, train, test), nprocs=2)
    write(out/'done.json', {k: sha256(out/f'{k}.json') for k in ('protocol', *ARMS)})


if __name__ == '__main__':
    main()

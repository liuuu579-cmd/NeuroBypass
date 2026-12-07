"""Timing-only audit of frozen Stage33 trials. Never reads correctness values.

This creates new artifacts exclusively; route choices stay frozen. The matched
static counterfactual is a diagnostic estimate, not a measured new policy.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(values):
    ordered = sorted(values)
    return {
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'p95': ordered[min(len(ordered)-1, int(.95*len(ordered)))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    trials = []
    for line in args.trials.open():
        raw = json.loads(line)
        # Restrict the analysis to timing, identity and already-frozen routes.
        trial = {key: raw[key] for key in (
            'policy_id', 'kind', 'arm', 'repeat', 'rank', 'reference_k',
            'dataset_wall_seconds', 'route_counts')}
        trial['requests'] = [{key: item[key] for key in (
            'global_id', 'k', 'route_seconds', 'request_seconds', 'prompt_tokens')}
            for item in raw['requests']]
        trials.append(trial)
    static = {(t['repeat'], t['reference_k']):
        {r['global_id']: r for r in t['requests']}
        for t in trials if t['arm'] == 'physical_static'}
    grouped = defaultdict(list)
    for trial in trials:
        grouped[trial['policy_id']].append(trial)
    rows = []
    for name, group in grouped.items():
        route, residual, potential, total_delta, requests_ms = [], [], [], [], []
        for trial in group:
            for request in trial['requests']:
                matched = static[trial['repeat'], request['k']][request['global_id']]
                baseline = static[trial['repeat'], trial['reference_k']][request['global_id']]
                route.append(1000*request['route_seconds'])
                residual.append(1000*(request['request_seconds']-request['route_seconds']
                    - matched['request_seconds']+matched['route_seconds']))
                potential.append(1000*(baseline['request_seconds']-matched['request_seconds']))
                total_delta.append(1000*(request['request_seconds']-baseline['request_seconds']))
                requests_ms.append(1000*request['request_seconds'])
        rows.append({
            'policy_id': name, 'kind': group[0]['kind'], 'rank': group[0]['rank'],
            'reference_k': group[0]['reference_k'], 'repeats': len(group),
            'records_per_repeat': len(group[0]['requests']),
            'dataset_seconds': describe([t['dataset_wall_seconds'] for t in group]),
            'routing_ms': describe(route), 'request_ms': describe(requests_ms),
            'scoring_residual_vs_matched_static_ms': describe(residual),
            'potential_savings_if_routes_cost_matched_physical_static_ms': describe(potential),
            'observed_request_delta_vs_reference_static_ms': describe(total_delta),
            'route_counts': group[0]['route_counts'],
        })
    result = {
        'purpose': 'Frozen-route timing decomposition only; no quality-based selection.',
        'input': str(args.trials.resolve()), 'input_sha256': digest(args.trials),
        'program_sha256': digest(Path(__file__)), 'rows': rows,
        'limitations': [
            'Matched static runs occur at different wall times; residual includes drift/noise.',
            'route_seconds aggregates embedding, encoder, device/host synchronization and selection.',
            'The source never recorded separate embedding/encoder/dispatch timings.',
            'Potential savings are a counterfactual derived from frozen decisions, not a new timing run.',
            'Private holdout correctness and task scores are not analyzed or used to choose policies.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'policies': len(rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

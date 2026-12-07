"""Small CPU OPT checks for resident dispatch; creates only new artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import DynamicCache, OPTConfig, OPTForCausalLM

from prompt_fixed_core_v1 import FixedRouteSession
from route5_compact_resident_v1 import CompactResident


def snapshot(model):
    return [(name, id(value), value.data_ptr(), str(value.dtype), str(value.device), value._version)
            for name, value in model.named_parameters()]


def rejected(callback, kind):
    try:
        callback()
    except kind:
        return True
    raise AssertionError(f'Expected {kind.__name__}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.manual_seed(340579)
    config = OPTConfig(vocab_size=53, hidden_size=16, word_embed_proj_dim=16,
        ffn_dim=32, num_hidden_layers=6, num_attention_heads=2,
        max_position_embeddings=32, dropout=0, attention_dropout=0,
        _attn_implementation='eager')
    model = OPTForCausalLM(config).eval().requires_grad_(False)
    routes = [[2], [3, 4], [2, 4], [2, 3, 4, 5]]
    bank = CompactResident(model, routes)
    ids = torch.tensor([[2, 8, 6, 9, 11, 3]])
    initial = snapshot(model)
    hooks_before = len(model._forward_pre_hooks)
    errors, results = [], []
    with torch.inference_mode():
        for index, skips in enumerate(routes):
            baseline = FixedRouteSession(model, skips)
            baseline_prefill = baseline.forward(ids[:, :4])
            baseline_continuation = baseline.forward(ids[:, 4:])
            baseline_bytes = baseline.cache_bytes()
            # Simulate Runtime.restore_indices rebuilding the wrapper.
            wrapper = torch.nn.ModuleList(list(model.model.decoder.layers))
            model.model.decoder.layers = wrapper
            with bank.route(index):
                compact = FixedRouteSession(model, [])
                compact_prefill = compact.forward(ids[:, :4])
                compact_continuation = compact.forward(ids[:, 4:])
                error = max((baseline_prefill-compact_prefill).abs().max().item(),
                    (baseline_continuation-compact_continuation).abs().max().item())
                assert error <= 1e-7
                assert compact.cache_bytes() == baseline_bytes
                assert all(compact.cache.get_seq_length(i) == 6
                    for i in range(len(model.model.decoder.layers)))
                assert torch.equal(baseline_continuation.argmax(-1), compact_continuation.argmax(-1))
                errors.append(error)
                results.append({'route': skips, 'max_logit_abs_error': error,
                    'cache_bytes': baseline_bytes, 'cache_lengths_passed': True})
            assert model.model.decoder.layers is wrapper
            assert snapshot(model) == initial
            assert len(model._forward_pre_hooks) == hooks_before
        cached = None
        with bank.route(0):
            session = FixedRouteSession(model, [])
            session.forward(ids[:, :3])
            cached = session.cache
            def nested():
                with bank.route(1):
                    pass
            assert rejected(nested, RuntimeError)
        for index in (0, 1):
            with bank.route(index):
                assert rejected(lambda: model(ids[:, :1], past_key_values=cached,
                    use_cache=True), ValueError)
        foreign = DynamicCache()
        model(ids[:, :3], past_key_values=foreign, use_cache=True)
        with bank.route(0):
            assert rejected(lambda: model(ids[:, :1], past_key_values=foreign,
                use_cache=True), ValueError)
            assert rejected(lambda: model(ids[:, :1], use_cache=True), ValueError)
        wrapper = model.model.decoder.layers
        def throw_inside():
            with bank.route(2):
                raise LookupError('Deliberate exception for restore check')
        assert rejected(throw_inside, LookupError)
        assert model.model.decoder.layers is wrapper
        bank._check_restored()
        assert snapshot(model) == initial
        assert len(model._forward_pre_hooks) == hooks_before
    source = Path(__file__).with_name('route5_compact_resident_v1.py')
    result = {'passed': True, 'device': 'cpu', 'routes': results,
        'max_logit_abs_error': max(errors), 'wrapper_reconstruction_supported': True,
        'nested_context_rejected': True, 'cross_request_cache_rejected': True,
        'foreign_populated_cache_rejected': True, 'exception_restoration_passed': True,
        'parameters_identity_pointer_dtype_device_version_unchanged': True,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()

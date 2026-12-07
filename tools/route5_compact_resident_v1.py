"""Serial prompt-fixed dispatch through prebuilt views of resident OPT layers.

All full-model weights remain resident. This helper never copies, transfers or
changes parameters and makes no weight-memory saving claim. Each route context
must contain exactly one request's independent fresh-cache sessions (for example
its multiple-choice options). Drop those sessions before leaving the context.
Never reuse a cache outside its context or switch a populated cache to a new
route. Shared-model concurrent inference is unsupported and nested/overlapping
contexts are rejected. A cheap temporary pre-hook binds explicitly supplied
caches to original layer IDs, detecting accidental reuse inside later contexts.

Usage:
    bank = CompactResident(model, [route['skips'] for route in routes])
    with bank.route(index):
        result = cached_score(model, record, [], device)

The original layer container, original indices, configs and hook state are
restored even if scoring raises. Context boundaries do not synchronize CUDA;
callers own normal request ordering and any measurement synchronization.
"""
import contextlib
import threading

import torch.nn as nn


class CompactResident:
    _owner_attribute = '_neurobypass_compact_resident_owner'
    _cache_attribute = '_neurobypass_compact_original_layers'

    def __init__(self, model, routes_skips):
        self.model = model
        self.decoder = model.model.decoder
        self.original_layers = self.decoder.layers
        self.count = len(self.original_layers)
        self.original_indices = tuple(layer.self_attn.layer_idx
            for layer in self.original_layers)
        self.configs = []
        for config in (model.config, self.decoder.config):
            if not any(config is item[0] for item in self.configs):
                self.configs.append((config, config.num_hidden_layers))
        if any(count != self.count for _, count in self.configs):
            raise ValueError('Construct CompactResident from the original full model')
        self.skips, self.kept_indices, self.views = [], [], []
        for values in routes_skips:
            if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
                raise ValueError('Skip indices must be Python integers')
            route = tuple(sorted(values))
            if len(set(route)) != len(route) or any(i < 2 or i >= self.count for i in route):
                raise ValueError('Routes must contain unique valid unprotected original indices')
            kept = tuple(i for i in range(self.count) if i not in set(route))
            self.skips.append(route)
            self.kept_indices.append(kept)
            self.views.append(nn.ModuleList([self.original_layers[i] for i in kept]))
        if not self.views:
            raise ValueError('At least one route is required')
        self._lock = threading.Lock()
        self._active = None

    def _check_restored(self):
        # Runtime.restore_indices may rebuild a ModuleList around the same
        # original objects. Accept that wrapper, but never a reordered bank.
        current = self.decoder.layers
        if len(current) != self.count or any(a is not b for a, b in zip(current, self.original_layers)):
            raise RuntimeError('Original layer identities/order changed outside CompactResident')
        if tuple(layer.self_attn.layer_idx for layer in self.original_layers) != self.original_indices:
            raise RuntimeError('Layer indices were changed outside CompactResident')
        if any(config.num_hidden_layers != original for config, original in self.configs):
            raise RuntimeError('Layer count was changed outside CompactResident')

    def _bind_cache(self, signature, context_identity):
        def guard(module, args, kwargs):
            cache = kwargs.get('past_key_values')
            use_cache = kwargs.get('use_cache', module.config.use_cache)
            if cache is None:
                if use_cache:
                    raise ValueError('Supply an explicit fresh cache for compact routing')
                return None
            if not hasattr(cache, 'get_seq_length'):
                raise ValueError('Compact routing requires a cache with get_seq_length')
            expected = (signature, context_identity)
            previous = getattr(cache, self._cache_attribute, None)
            if previous is None:
                if cache.get_seq_length() != 0:
                    raise ValueError('Cannot adopt an already-populated cache')
                setattr(cache, self._cache_attribute, expected)
            elif previous != expected:
                raise ValueError('Cache belongs to a different route or request context')
            return None
        return guard

    @contextlib.contextmanager
    def route(self, index):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.views):
            raise ValueError('Invalid route index')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('CompactResident supports one request at a time')
        hook = None
        acquired_model = False
        entry_layers = None
        try:
            if getattr(self.model, self._owner_attribute, None) is not None:
                raise RuntimeError('Another compact context is already using this model')
            self._check_restored()
            entry_layers = self.decoder.layers
            setattr(self.model, self._owner_attribute, self)
            acquired_model = True
            self._active = index
            self.decoder.layers = self.views[index]
            for compact_index, layer in enumerate(self.views[index]):
                layer.self_attn.layer_idx = compact_index
            for config, _ in self.configs:
                config.num_hidden_layers = len(self.views[index])
            # An object token distinguishes two successive requests even when
            # they choose the same layer combination. No global registry grows.
            hook = self.model.register_forward_pre_hook(
                self._bind_cache(self.kept_indices[index], object()), with_kwargs=True)
            yield self
        finally:
            if acquired_model:
                if hook is not None:
                    hook.remove()
                self.decoder.layers = entry_layers
                for layer, original_index in zip(self.original_layers, self.original_indices):
                    layer.self_attn.layer_idx = original_index
                for config, original_count in self.configs:
                    config.num_hidden_layers = original_count
                delattr(self.model, self._owner_attribute)
                self._active = None
            self._lock.release()

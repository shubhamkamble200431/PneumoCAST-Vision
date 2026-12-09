import importlib
import json
from pathlib import Path
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def device_from_env():
    import os
    value = os.getenv('PTX_DEVICE', 'auto').lower()
    if value == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    if value not in ('cpu', 'cuda'):
        raise RuntimeError('PTX_DEVICE must be auto, cpu or cuda')
    if value == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    return torch.device(value)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class TorchScriptAdapter:
    """Only for a trusted, verified inference wrapper, NOT raw state_dict files.
    Input: uint8 grayscale [1,1,H,W], original image coordinates.
    Output: dict[str, Tensor] with final binary mask; optional boundary_mask,
    lung_mask, classification_score. Wrapper owns all model-specific processing.
    """
    def __init__(self, checkpoint, device):
        self.device = device
        self.model = torch.jit.load(str(checkpoint), map_location=device).eval()

    def predict(self, gray):
        x = torch.from_numpy(np.ascontiguousarray(gray)).unsqueeze(0).unsqueeze(0).to(self.device)
        result = self.model(x)
        if not isinstance(result, dict):
            raise ValueError('TorchScript wrapper must return a dictionary with mask')
        return {k: v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in result.items()}


class Registry:
    def __init__(self):
        self.device = device_from_env()
        self.specs = {m['id']: m for m in json.loads((ROOT/'models.json').read_text(encoding='utf-8'))}
        self.cache = {}

    def path(self, spec):
        p = (ROOT/spec['checkpoint']).resolve()
        if not p.is_relative_to(ROOT/'models'):
            raise ValueError('Checkpoint must be inside models/')
        return p

    def available(self, spec):
        return bool(spec.get('enabled')) and self.path(spec).is_file()

    def list(self):
        return [dict(id=s['id'], name=s['name'], description=s.get('description',''),
                     available=self.available(s), loaded=s['id'] in self.cache,
                     operating_point=(getattr(self.cache.get(s['id']),'metadata',None) or {}).get('operating_point',s.get('operating_point','Not specified')),
                     reason='' if self.available(s) else s.get('unavailable_reason','Checkpoint missing or disabled'))
                for s in self.specs.values()]

    def get(self, model_id):
        spec = self.specs.get(model_id)
        if spec is None:
            raise ValueError('Unknown model')
        if not self.available(spec):
            raise ValueError(spec.get('unavailable_reason', 'Model is not enabled or checkpoint is missing'))
        if model_id in self.cache:
            return self.cache[model_id], 0.0, False
        start = time.perf_counter()
        # Keep one model resident to avoid exhausting GPU memory as models are switched.
        self.cache.clear()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        if spec['kind'] == 'python':
            adapter = importlib.import_module(spec['adapter']).load(self.path(spec), self.device)
        elif spec['kind'] == 'torchscript':
            adapter = TorchScriptAdapter(self.path(spec), self.device)
        else:
            raise ValueError('Unsupported adapter type')
        sync(self.device)
        self.cache[model_id] = adapter
        return adapter, (time.perf_counter()-start)*1000, True

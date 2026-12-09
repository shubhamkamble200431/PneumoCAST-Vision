"""Shared config-driven inference adapter for PneumoCAST and PneumoCAST-Lite checkpoints.
Default operating point from pipeline.full_evaluation (NOT validation tuned).
The float threshold is applied as in the original predict.py CLI.
"""
import time
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from .ptxseg.model import build_model
from .ptxseg.pipeline import preprocess_for_inference
from .ptxseg.engine import forward_probs, _max_prob
from .ptxseg.metrics import gate_scores, remove_small
from .ptxseg.utils import get_amp_dtype


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class PneumoCASTAdapter:
    def __init__(self, checkpoint, device):
        self.device = device
        # Load only the trusted tensor/config dictionary; no arbitrary pickle execution.
        ckpt = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        cfg = ckpt['config']
        self.model = build_model(cfg['model'], pretrained_override=False)
        self.model.load_state_dict(ckpt['model'], strict=True)
        self.model.to(device).eval()
        self.size = int(cfg['data']['image_size'])
        self.multi_view = bool(cfg['model'].get('multi_view', True))
        self.tta = bool(cfg['eval'].get('tta', True))
        self.amp_dtype = get_amp_dtype(device, cfg['train'].get('amp', 'auto'))
        self.params = {'pixel_thr': 0.5, 'gate_thr': 0.5,
                       'gate_mode': 'cls' if cfg['model'].get('use_cls_head', True) else 'max',
                       'min_area': 0}
        sidecar = Path(checkpoint).with_suffix('.results.json')
        operating = 'Default (not validation-tuned)'
        if sidecar.is_file():
            info = json.loads(sidecar.read_text(encoding='utf-8-sig'))
            if 'seed' in info and int(info['seed']) != int(ckpt['seed']):
                raise ValueError('results.json seed differs from checkpoint')
            params = info['postprocess']
            self.params = {'pixel_thr': float(params['pixel_thr']), 'gate_thr': float(params['gate_thr']),
                           'gate_mode': params['gate_mode'], 'min_area': int(params['min_area'])}
            if not (0 <= self.params['pixel_thr'] <= 1 and 0 <= self.params['gate_thr'] <= 1 and self.params['gate_mode'] in ('cls','max','mean') and self.params['min_area'] >= 0):
                raise ValueError('Invalid results.json postprocessing settings')
            if 'eval_resolution' in info and int(info['eval_resolution']) != self.size:
                raise ValueError('results.json resolution differs from checkpoint')
            if 'tta_hflip' in info and bool(info['tta_hflip']) != self.tta:
                raise ValueError('results.json TTA differs from checkpoint')
            operating = 'Validation-tuned settings from supplied results.json (float CLI inference)'
        self.metadata = {'encoder': cfg['model']['encoder'], 'seed': int(ckpt['seed']),
                         'input_size': self.size, 'tta_hflip': self.tta,
                         'precision': str(self.amp_dtype or torch.float32),
                         'parameters': sum(p.numel() for p in self.model.parameters()),
                         'postprocess': self.params, 'operating_point': operating,
                         'threshold_implementation': 'Float probabilities, as in original predict.py'}

    @torch.inference_mode()
    def predict(self, gray):
        _sync(self.device)
        t = time.perf_counter()
        _, x = preprocess_for_inference(gray, self.size, self.multi_view)
        x = x.to(self.device)
        _sync(self.device)
        pre_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        seg, cls = forward_probs([self.model], x, self.device, self.amp_dtype, tta=self.tta)
        _sync(self.device)
        forward_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        mx = _max_prob(seg).cpu().numpy()
        cls_np = cls.cpu().numpy() if cls is not None else None
        score = float(gate_scores(cls_np, mx, self.params['gate_mode'])[0])
        prob = seg[0].cpu().numpy()
        if not np.isfinite(prob).all() or not np.isfinite(score):
            raise ValueError('Model produced non-finite output')
        if score >= self.params['gate_thr']:
            pred = remove_small(prob >= self.params['pixel_thr'], self.params['min_area'])
        else:
            pred = np.zeros_like(prob, dtype=bool)
        h, w = gray.shape
        mask = cv2.resize(pred.astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST)
        post_ms = (time.perf_counter() - t) * 1000
        return {'mask': mask, 'classification_score': score,
                'model_details': self.metadata,
                'stage_timing': {'preprocess_ms': pre_ms, 'forward_tta_ms': forward_ms,
                                 'postprocess_ms': post_ms}}


def load(checkpoint, device):
    return PneumoCASTAdapter(checkpoint, device)

"""Inference for the seven supplied reference architectures; never downloads pretrained weights."""
import json, time
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from .baselines.engine import prep


def build(name):
    if name == 'ptxsegnet':
        from .baselines.models.ptxsegnet import PTXSegNet
        return PTXSegNet()
    if name in ('unet_resnet50','unet_effnetb4'):
        from .baselines.models.torchvision_unets import UNetResNet50, UNetEfficientNetB4
        return (UNetResNet50 if name=='unet_resnet50' else UNetEfficientNetB4)(pretrained=False)
    if name=='unet_effnetb0':
        from .baselines.models.unet_effnetb0 import UNetEffNetB0
        return UNetEffNetB0(pretrained=False)
    if name in ('unet_resnet34','unetpp_resnet34','manet_resnet34'):
        import segmentation_models_pytorch as smp
        cls={'unet_resnet34':smp.Unet,'unetpp_resnet34':smp.UnetPlusPlus,'manet_resnet34':smp.MAnet}[name]
        return cls('resnet34', encoder_weights=None, in_channels=3, classes=1)
    raise ValueError('Unknown reference architecture')


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def finish_mask(prob, threshold, area):
    # Original reference pipeline: strict > threshold, 8-connected filtering.
    m=(prob > threshold).astype(np.uint8)
    if area>0 and m.any():
        k, labels, stats, _=cv2.connectedComponentsWithStats(m, connectivity=8)
        keep=np.zeros(k,dtype=bool); keep[1:]=stats[1:,cv2.CC_STAT_AREA]>=area
        m=keep[labels].astype(np.uint8)
    return m


class BaselineAdapter:
    def __init__(self, checkpoint, device):
        self.device=device
        checkpoint=Path(checkpoint)
        name=checkpoint.parent.parent.name
        seed_text=checkpoint.parent.name.removeprefix('seed_')
        seed=int(seed_text) if seed_text.isdigit() else None
        exp=yaml.safe_load((Path(__file__).parent/'baselines/experiment.yaml').read_text())
        cfg=dict(exp['models'][name]); self.threshold=.5; self.area=0
        operating='Default (not validation-tuned)'; config_source='Supplied experiment.yaml; confirm actual training settings'
        sidecar=checkpoint.with_name('metrics.json')
        if sidecar.is_file():
            info=json.loads(sidecar.read_text(encoding='utf-8-sig'))
            if info['model']!=name or (seed is not None and int(info['seed'])!=seed): raise ValueError('metrics.json model/seed mismatch')
            seed=int(info['seed'])
            cfg.update(info['config']); self.threshold=float(info['tuned_threshold'])
            operating='Validation-tuned settings from supplied metrics.json'; config_source='Checkpoint-associated metrics.json'
        self.size=int(cfg['size']); self.norm=cfg['norm']
        if self.size not in (256,512,1024) or self.norm not in ('unit','imagenet1','imagenet3'): raise ValueError('Unsupported resolution/normalization')
        if sidecar.is_file(): self.area=int(float(info['tuned_min_area_512'])*(self.size/512)**2)
        if not 0<=self.threshold<=1 or self.area<0: raise ValueError('Invalid tuned settings')
        self.model=build(name)
        state=torch.load(str(checkpoint),map_location='cpu',weights_only=True)
        self.model.load_state_dict(state,strict=True); self.model.to(device).eval()
        self.amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
        self.metadata={'encoder':name,'seed':seed if seed is not None else 'unknown (no matching run metadata)','input_size':self.size,'parameters':sum(p.numel() for p in self.model.parameters()),'precision':'BF16 autocast' if self.amp else 'FP32','tta_hflip':False,'postprocess':{'pixel_thr':self.threshold,'gate_mode':None,'gate_thr':None,'min_area':self.area},'operating_point':operating,'config_source':config_source,'threshold_implementation':'Strict > on float16 probabilities, as in reference engine.py; no classification gate'}

    @torch.inference_mode()
    def predict(self,gray):
        sync(self.device); t=time.perf_counter()
        # Original preprocessing always uses INTER_AREA.
        x=cv2.resize(gray,(self.size,self.size),interpolation=cv2.INTER_AREA)
        x=prep(x[None],self.norm,self.device); sync(self.device); pre=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16,enabled=self.amp):
            out=self.model(x)
        if isinstance(out,tuple): out=out[0]
        prob=torch.sigmoid(out.float()).squeeze(0).squeeze(0).half().cpu().numpy(); sync(self.device)
        forward=(time.perf_counter()-t)*1000; t=time.perf_counter()
        if prob.shape!=(self.size,self.size) or not np.isfinite(prob).all(): raise ValueError('Invalid network output')
        # Match torch half comparison semantics, including threshold rounding.
        mask=finish_mask(prob,np.float16(self.threshold),self.area)
        mask=cv2.resize(mask,gray.shape[::-1],interpolation=cv2.INTER_NEAREST)
        return {'mask':mask,'model_details':self.metadata,'stage_timing':{'preprocess_ms':pre,'forward_tta_ms':forward,'postprocess_ms':(time.perf_counter()-t)*1000}}


def load(checkpoint,device): return BaselineAdapter(checkpoint,device)

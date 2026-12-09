import base64
import gc
import json
import subprocess
import sys
import tempfile
import hashlib
import io
import logging
import math
import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from batch_analysis import MAX_ARCHIVE_BYTES, process_batch
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from model_registry import ROOT, Registry, sync
from power_monitor import PowerMonitor
from benchmark_metrics import RamMonitor, estimate_flops
from reported_accuracy import get_reported, match_reported

app = FastAPI(title='PneumoVision', version='3.0')
registry = Registry()
lock = threading.Lock()  # serial execution for meaningful single-request measurements
log = logging.getLogger('pneumovision')
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 4096 * 4096


def ms(t):
    return (time.perf_counter()-t)*1000


def decode(raw):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG'):
                raise ValueError('Only PNG and JPEG images are supported')
            if im.width * im.height > MAX_PIXELS:
                raise ValueError('Image dimensions exceed the 4096 × 4096 pixel budget')
            if im.mode not in ('L','RGB','RGBA','P'):
                raise ValueError('Only 8-bit images supported; use your verified DICOM conversion pipeline')
            return np.array(im.convert('L'), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError('Invalid or unreadable image') from e


def binary(value, name):
    arr = np.asarray(value)
    if arr.ndim == 4 and arr.shape[:2] == (1,1): arr = arr[0,0]
    elif arr.ndim == 3 and arr.shape[0] == 1: arr = arr[0]
    if arr.ndim != 2 or not arr.size or arr.size > MAX_PIXELS:
        raise ValueError(f'{name} must be a nonempty 2-D mask')
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f'{name} must be binary 0/1; apply exact model post-processing in the adapter')
    return arr.astype(np.uint8)


def png(arr):
    buff = io.BytesIO()
    Image.fromarray(arr).save(buff, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buff.getvalue()).decode('ascii')


def severity(mask):
    # Only the geometric heuristic from the supplied code; no diagnosis or treatment.
    area = int(mask.sum())
    fraction = 100.0 * area / mask.size
    estimated = area / (0.4 * mask.size) * 100.0  # original geometric proxy
    return {'predicted_lesion': bool(area), 'lesion_pixels': area,
            'mask_width': int(mask.shape[1]), 'mask_height': int(mask.shape[0]),
            'image_area_percent': fraction, 'legacy_area_estimate_percent': estimated,
            'method': 'Predicted lesion pixels / (0.4 × total mask pixels) × 100. Assumed denominator, not measured lung area.',
            'lung_wise_ratio': None,
            'note': 'Experimental geometry only; no validated severity category, physical area, diagnosis or treatment. An empty mask does not exclude pneumothorax.'}


def predict(adapter, gray):
    sync(registry.device)
    t = time.perf_counter()
    with torch.inference_mode():
        result = adapter.predict(gray)
    sync(registry.device)
    elapsed = ms(t)
    if not isinstance(result, dict) or 'mask' not in result:
        raise ValueError('Adapter must return a dictionary with a final binary mask')
    return result, elapsed


def describe(result):
    mask = binary(result['mask'], 'mask')
    measurement = severity(mask)
    # Optional true lung masks: side identity must come from verified adapter, not image position.
    if 'left_lung_mask' in result and 'right_lung_mask' in result:
        left = binary(result['left_lung_mask'], 'left_lung_mask')
        right = binary(result['right_lung_mask'], 'right_lung_mask')
        if left.shape != mask.shape or right.shape != mask.shape:
            raise ValueError('Lung masks must align with the lesion mask')
        if np.any(left & right):
            raise ValueError('Lung masks overlap; invalid laterality output')
        # No implicit assignment: require explicitly supplied lesion-by-side masks.
        if 'left_ptx_mask' in result and 'right_ptx_mask' in result:
            lp = binary(result['left_ptx_mask'], 'left_ptx_mask')
            rp = binary(result['right_ptx_mask'], 'right_ptx_mask')
            if lp.shape != mask.shape or rp.shape != mask.shape or np.any(lp & rp) or np.any((lp | rp) != mask):
                raise ValueError('Side-specific lesion masks must partition the predicted mask')
            measurement['lung_wise_ratio'] = {side: float(100*p.sum()/l.sum()) if l.sum() else None for side,p,l in [('left',lp,left),('right',rp,right)]}
    return mask, measurement


def environment():
    return {'device': str(registry.device), 'hardware': torch.cuda.get_device_name(registry.device) if registry.device.type=='cuda' else (platform.processor() or platform.machine()), 'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'os': platform.platform(), 'batch_size': 1, 'torch_cpu_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(), 'python': platform.python_version()}


def analyze(raw, model_id):
    start = time.perf_counter()
    t = time.perf_counter(); gray = decode(raw); decode_ms = ms(t)
    with lock:
        adapter, load_ms, cold = registry.get(model_id)
        result, inference_ms = predict(adapter, gray)
        t = time.perf_counter(); mask, measurement = describe(result); measure_ms = ms(t)
        t = time.perf_counter()
        # Adapter contract: mask is spatially aligned to full original field of view.
        shown = cv2.resize(mask, (gray.shape[1],gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        images = {'original': png(gray), 'mask': png(shown*255)}
        if 'boundary_mask' in result:
            b = binary(result['boundary_mask'], 'boundary_mask')
            images['boundary'] = png(cv2.resize(b, (gray.shape[1],gray.shape[0]), interpolation=cv2.INTER_NEAREST)*255)
        # Transparent amber overlay for frontend opacity control.
        rgba = np.zeros((*gray.shape,4), dtype=np.uint8)
        rgba[shown.astype(bool)] = [255,170,51,255]
        images['overlay'] = png(rgba)
        score = None
        if 'classification_score' in result:
            s = np.asarray(result['classification_score'])
            if s.size != 1 or not np.isfinite(s).all(): raise ValueError('Invalid classification score')
            score = float(s.item())
        render_ms = ms(t)
        spec = registry.specs[model_id]
        return {'model':spec['name'], 'model_id':model_id,'checkpoint':Path(spec['checkpoint']).name,
                'operating_point':(result.get('model_details') or {}).get('operating_point',spec.get('operating_point','Not specified')), 'images':images,
                'measurement':measurement,'classification_score':score,'cold_load':cold,
                'model_details':result.get('model_details'), 'stage_timing':result.get('stage_timing'),
                'timing':{'decode_ms':decode_ms,'model_load_ms':load_ms,'adapter_ms':inference_ms,
                          'measurement_ms':measure_ms,'encode_ms':render_ms,'server_compute_ms':ms(start)},
                'environment':environment()}


def benchmark(raw, model_id, warmup, runs):
    gray = decode(raw)
    with lock:
        adapter, load_ms, cold = registry.get(model_id)
        for _ in range(warmup): predict(adapter, gray)
        if registry.device.type == 'cuda':
            sync(registry.device)
            torch.cuda.reset_peak_memory_stats(registry.device)
        times=[]; stages={}
        monitor=PowerMonitor(registry.device)
        ram=RamMonitor()
        try:
            ram.start()
            monitor.start()
            for _ in range(runs):
                result, elapsed=predict(adapter,gray)
                times.append(elapsed)
                for key,value in (result.get('stage_timing') or {}).items():
                    stages.setdefault(key,[]).append(value)
                # Avoid retaining per-image output tensors during the next prediction.
                del result
            power=monitor.finish(runs)
        finally:
            monitor.close()
            ram_metrics=ram.finish()
        peak_bytes=torch.cuda.max_memory_allocated(registry.device) if registry.device.type=='cuda' else None
        def stats(a):
            return {'mean_ms':float(np.mean(a)), 'median_ms':float(np.median(a)),
                    'sd_ms':float(np.std(a,ddof=1)) if len(a)>1 else 0.0,
                    'p95_ms':float(np.percentile(a,95)), 'min_ms':float(min(a)), 'max_ms':float(max(a))}
        mean_ms=float(np.mean(times))
        spec=registry.specs[model_id]
        path=registry.path(spec)
        size=path.stat().st_size
        parameters=sum(p.numel() for p in adapter.model.parameters())
        complexity=estimate_flops(adapter, gray, registry.device)
        return {'model':spec['name'],'model_id':model_id,
                'checkpoint':Path(spec['checkpoint']).name,
                'operating_point':(getattr(adapter,'metadata',None) or {}).get('operating_point',spec.get('operating_point','Not specified')),
                'runs':runs,'warmup':warmup,'load_ms':load_ms,'cold_load':cold,
                'average_inference_latency_ms':mean_ms,
                'throughput_images_per_second':1000.0/mean_ms,
                'p95_inference_latency_ms':float(np.percentile(times,95)),
                'parameters_millions':parameters/1e6, 'parameters':parameters,
                **ram_metrics, **complexity,
                'matches_reported_checkpoint':match_reported(model_id,path),
                **power,
                'peak_gpu_memory_gb':peak_bytes/1e9 if peak_bytes is not None else None,
                'model_size_mb':size/1e6,
                'checkpoint_bytes':size,
                'input':{'width':int(gray.shape[1]),'height':int(gray.shape[0]),'sha256':hashlib.sha256(raw).hexdigest()},
                'adapter':stats(times),'serial_images_per_second':1000.0/mean_ms,
                'peak_allocated_vram_mib':peak_bytes/1048576 if peak_bytes is not None else None,
                'raw_adapter_ms':times,'environment':environment(),
                'model_details':getattr(adapter,'metadata',None),
                'stage_stats':{k:stats(v) for k,v in stages.items()}, 'raw_stage_ms':stages,
                'note':'Batch size one, repeated same-image warm adapter benchmark. Includes preprocessing, forward/TTA, postprocessing; excludes load, decode, area measurement, upload and rendering. Throughput = 1000 / mean adapter latency. GPU peak is PyTorch allocated tensor memory (GB, decimal), not full driver memory. Size is checkpoint file size (MB, decimal). Energy/power cover the entire measured loop, not just GPU kernels.'}


def benchmark_isolated(raw, model_id, warmup, runs):
    # Release the review model before starting an independent worker. The parent lock
    # prevents other local requests from running inference while the benchmark runs.
    with lock:
        spec=registry.specs.get(model_id)
        if spec is None or not registry.available(spec): raise ValueError('Model unavailable or unknown')
        registry.cache.clear(); gc.collect()
        if registry.device.type=='cuda': torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(prefix='pneumovision-bench-') as tmp:
            out=Path(tmp)/'result.json'
            cmd=[sys.executable,str(ROOT/'benchmark_worker.py'),str(out),json.dumps(spec),str(warmup),str(runs)]
            proc=subprocess.run(cmd,input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT,timeout=7200)
            if proc.returncode or not out.exists():
                log.error('Benchmark worker failed: %s',proc.stderr.decode(errors='replace')[-5000:])
                raise RuntimeError('Benchmark worker failed; see server terminal')
            result=json.loads(out.read_text(encoding='utf-8'))
            result['isolated_process']=True
            return result


@app.get('/api/reported-accuracy')
def reported_accuracy():
    return {'rows':get_reported(),'note':'Historical test results, not new measurements. PneumoCAST-Lite includes separately identified three-seed paper means where individual metrics are unavailable. PneumoCAST pixel recall was not supplied.'}


@app.get('/api/models')
def models():
    return {'models':registry.list(),'environment':environment()}


async def read_upload(file):
    try:
        raw=await file.read(MAX_BYTES+1)
    finally:
        await file.close()
    if not raw or len(raw)>MAX_BYTES: raise HTTPException(400,'Upload a nonempty PNG/JPEG no larger than 10 MB')
    return raw


@app.post('/api/analyze')
async def api_analyze(file:UploadFile=File(...), model_id:str=Form(...)):
    raw=await read_upload(file)
    try: return await run_in_threadpool(analyze,raw,model_id)
    except ValueError as e: raise HTTPException(400,str(e)) from e
    except Exception as e:
        log.exception('Inference failed')
        raise HTTPException(500,'Model execution failed. Check the server terminal and verify the adapter.') from e


@app.post('/api/batch')
async def api_batch(file:UploadFile=File(...), model_id:str=Form(...)):
    try:
        raw = await file.read(MAX_ARCHIVE_BYTES + 1)
    finally:
        await file.close()
    spec = registry.specs.get(model_id)
    if spec is None or not registry.available(spec):
        raise HTTPException(400, 'Model unavailable or unknown')
    try:
        path, total, ok, positive = await run_in_threadpool(process_batch, raw, model_id, analyze)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        log.exception('Batch analysis failed')
        raise HTTPException(500, 'Batch analysis failed; see server terminal.') from e
    return FileResponse(path, media_type='application/zip', filename='pneumovision-batch-results.zip',
                        headers={'X-Batch-Total':str(total), 'X-Batch-Succeeded':str(ok),
                                 'X-Batch-Predicted-Positive':str(positive), 'Cache-Control':'no-store'},
                        background=BackgroundTask(path.unlink, missing_ok=True))


@app.post('/api/benchmark')
async def api_benchmark(file:UploadFile=File(...),model_id:str=Form(...),warmup:int=Form(5),runs:int=Form(30)):
    if not (1<=warmup<=20 and 5<=runs<=500): raise HTTPException(400,'Warmup 1–20, runs 5–500')
    raw=await read_upload(file)
    try: return await run_in_threadpool(benchmark_isolated,raw,model_id,warmup,runs)
    except ValueError as e: raise HTTPException(400,str(e)) from e
    except Exception as e:
        log.exception('Benchmark failed')
        raise HTTPException(500,'Benchmark failed. Check the server terminal.') from e


@app.middleware('http')
async def prevent_stale_frontend(request, call_next):
    response = await call_next(request)
    # Local research tool: do not let old HTML or assets survive a code update.
    if request.method == 'GET':
        response.headers['Cache-Control'] = 'no-store, max-age=0'
    return response

app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='website')

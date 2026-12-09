"""Strict checkpoint load and artificial-image forward test; not clinical validation."""
import argparse, json, sys, gc, traceback
import numpy as np
import torch
from model_registry import Registry
p=argparse.ArgumentParser();p.add_argument('--model',default='pneumocast_lite');a=p.parse_args()
r=Registry(); print('Device:',r.device,flush=True)
if r.device.type=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
ids=list(r.specs) if a.model=='all' else [a.model];failed=[]
for id in ids:
    print('\nLoading',id,flush=True)
    try:
        adapter,load_ms,_=r.get(id)
        print(f'Strict checkpoint load PASS ({load_ms:.1f} ms)',flush=True)
        gray=np.tile(np.arange(256,dtype=np.uint8),(256,1))
        with torch.inference_mode():out=adapter.predict(gray)
        assert out['mask'].shape==gray.shape and np.isin(out['mask'],[0,1]).all()
        print(json.dumps({'model':id,'smoke_test':'PASS','input':'artificial gradient, not an X-ray','details':out['model_details'],'stage_timing':out['stage_timing']},indent=2),flush=True)
    except Exception as e:
        failed.append(id);print(f'FAIL {id}: {type(e).__name__}: {e}',flush=True);traceback.print_exc()
    finally:
        r.cache.clear();adapter=None;gc.collect()
        if r.device.type=='cuda':torch.cuda.empty_cache()
print(f'\n{len(ids)-len(failed)}/{len(ids)} inference smoke tests passed.',flush=True)
if failed: print('Failed:',', '.join(failed));sys.exit(1)

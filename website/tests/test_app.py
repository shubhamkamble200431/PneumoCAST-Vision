import io
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from fastapi.testclient import TestClient
import app as server

class Synthetic(torch.nn.Module):
    def forward(self, x):
        # Deliberately artificial, NOT a trained medical model.
        return {'mask': (x > 127).to(torch.uint8)}


def test_integration():
    client=TestClient(server.app)
    assert client.get('/').status_code == 200
    assert 'PneumoVision' in client.get('/').text
    assert client.get('/pneumovision-v1.css').status_code == 200
    assert client.get('/pneumovision-v1.js').status_code == 200
    assert client.get('/api/models').status_code == 200
    assert not any(m['available'] for m in client.get('/api/models').json()['models'] if m['id']=='pneumocast_lite') or server.registry.specs['pneumocast_lite']['enabled']
    p=server.ROOT/'models'/'__synthetic_test__.pt'
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.jit.trace(Synthetic(),torch.zeros((1,1,16,16),dtype=torch.uint8),strict=False).save(str(p))
        server.registry.specs['__synthetic_test__']={'id':'__synthetic_test__','name':'Synthetic fixture','kind':'torchscript','checkpoint':'models/__synthetic_test__.pt','enabled':True}
        img=np.zeros((32,32),dtype=np.uint8);img[:8,:8]=255
        buf=io.BytesIO();Image.fromarray(img).save(buf,format='PNG'); raw=buf.getvalue()
        def file(): return {'file':('synthetic.png',raw,'image/png')}
        r=client.post('/api/analyze',files=file(),data={'model_id':'__synthetic_test__'});assert r.status_code==200,r.text
        data=r.json();assert data['measurement']['lesion_pixels']==64;assert abs(data['measurement']['legacy_area_estimate_percent']-15.625)<1e-8
        assert data['images']['mask'].startswith('data:image/png;base64,');assert data['timing']['adapter_ms']>0
        r=client.post('/api/benchmark',files=file(),data={'model_id':'__synthetic_test__','warmup':1,'runs':5});assert r.status_code==200,r.text
        d=r.json(); assert len(d['raw_adapter_ms'])==5
        assert d['average_inference_latency_ms']>0
        assert abs(d['throughput_images_per_second']*d['average_inference_latency_ms']-1000)<1e-8
        assert d['model_size_mb']==p.stat().st_size/1e6
        if server.registry.device.type=='cpu':
            assert all(d[k] is None for k in ('average_power_w','energy_per_inference_j','peak_gpu_memory_gb'))
        assert d['input']['width']==32 and d['input']['height']==32
        r=client.post('/api/analyze',files={'file':('bad.png',b'invalid','image/png')},data={'model_id':'__synthetic_test__'});assert r.status_code==400
        r=client.post('/api/analyze',files=file(),data={'model_id':'unknown'});assert r.status_code==400
    finally:
        server.registry.cache.pop('__synthetic_test__',None)
        server.registry.specs.pop('__synthetic_test__',None)
        p.unlink(missing_ok=True)

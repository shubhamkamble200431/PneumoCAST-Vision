import csv
import io
import zipfile
from PIL import Image
import numpy as np
import torch
from fastapi.testclient import TestClient
import app as server

class SyntheticBatch(torch.nn.Module):
    def forward(self, x):
        return {'mask': (x > 127).to(torch.uint8)}


def archive(items):
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z:
        for name, data in items:
            z.writestr(name, data)
    return b.getvalue()


def image(value):
    b=io.BytesIO(); arr=np.zeros((32,32),dtype=np.uint8);arr[:8,:8]=value
    Image.fromarray(arr).save(b,format='PNG');return b.getvalue()


def test_batch():
    p=server.ROOT/'models'/'__batch_test__.pt'; p.parent.mkdir(exist_ok=True)
    torch.jit.trace(SyntheticBatch(),torch.zeros((1,1,16,16),dtype=torch.uint8),strict=False).save(str(p))
    mid='__batch_test__';server.registry.specs[mid]={'id':mid,'name':'Synthetic batch fixture','kind':'torchscript','checkpoint':'models/__batch_test__.pt','enabled':True}
    client=TestClient(server.app)
    try:
        def post(data,model=mid):return client.post('/api/batch',files={'file':('test.zip',data,'application/zip')},data={'model_id':model})
        response=post(archive([('a/same.png',image(255)),('b/same.png',image(0)),('=formula.png',b'invalid'),('../escape.png',image(255)),('ignore.txt',b'not image')]))
        assert response.status_code==200,response.text
        assert response.headers['X-Batch-Total']=='4' and response.headers['X-Batch-Succeeded']=='3' and response.headers['X-Batch-Predicted-Positive']=='2'
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            names=z.namelist();assert len(names)==8 and all('..' not in x for x in names)
            rows=list(csv.DictReader(io.StringIO(z.read('results.csv').decode('utf-8-sig'))))
            assert rows[0]['experimental_severity_percent']=='15.625'
            assert rows[1]['predicted_lesion']=='False'
            assert rows[2]['status']=='failed' and rows[2]['image'].startswith("'=")
            assert rows[0]['mask']!=rows[1]['mask']
            for row in (rows[0],rows[1],rows[3]):
                with Image.open(io.BytesIO(z.read(row['mask']))) as mask: assert mask.size==(32,32)
                with Image.open(io.BytesIO(z.read(row['overlay']))) as overlay: assert overlay.size==(32,32)
        assert post(b'bad').status_code==400
        assert post(archive([('foo.txt',b'x')])).status_code==400
        assert post(archive([(f'{i}.png',image(0)) for i in range(101)])).status_code==400
        assert post(archive([('a.png',image(0))]),'unknown').status_code==400
        assert 'Batch analysis' in client.get('/').text
    finally:
        server.registry.cache.pop(mid,None);server.registry.specs.pop(mid,None);p.unlink(missing_ok=True)

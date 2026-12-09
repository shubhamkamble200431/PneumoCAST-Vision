"""Internal isolated benchmark process. Input image comes from stdin, never written to disk."""
import sys
import json
from pathlib import Path
import app

if __name__=='__main__':
    out=Path(sys.argv[1]); spec=json.loads(sys.argv[2]); warmup=int(sys.argv[3]); runs=int(sys.argv[4])
    app.registry.specs={spec['id']:spec}
    result=app.benchmark(sys.stdin.buffer.read(),spec['id'],warmup,runs)
    out.write_text(json.dumps(result,allow_nan=False),encoding='utf-8')

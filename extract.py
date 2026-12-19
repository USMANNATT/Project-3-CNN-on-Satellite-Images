# Historical notebook export only. Keep it separate from deployed results.
"""Regenerate Prism's results from the saved notebook outputs."""
import base64
import json
import re
from pathlib import Path

cells = json.loads(Path('main.ipynb').read_text(encoding='utf8'))['cells']
def output(i):
    return ''.join(''.join(o.get('text', [])) for o in cells[i]['outputs'])

epochs = [list(map(float, re.findall(r'[\d.]+', line.split('|', 1)[1])))
          for line in output(69).splitlines() if line.startswith('Epoch ')]
report = output(71)
metrics = re.findall(r'Test [^:]+:\s*([\d.]+)%', report)
rows = re.findall(r'^\s*(\w+)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s+(\d+)\s*$', report, re.M)
assert len(rows)==10 and len(metrics)==4 and len(epochs)==20
assert sum(int(r[-1]) for r in rows)==4050
Path('notebook_results.json').write_text(json.dumps(dict(epochs=epochs, metrics=metrics, rows=rows)))
png = next(o['data']['image/png'] for o in cells[71]['outputs'] if 'image/png' in o.get('data', {}))
Path('notebook_matrix.png').write_bytes(base64.b64decode(png))

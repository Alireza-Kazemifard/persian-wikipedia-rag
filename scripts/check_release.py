"""Check notebook format, cleared outputs and Python syntax (not a training run)."""
from pathlib import Path
import ast, json, re
root = Path(__file__).resolve().parents[1]
count = 0
for path in sorted((root / 'notebooks').rglob('*.ipynb')):
    obj = json.loads(path.read_text(encoding='utf-8'))
    for i, cell in enumerate(obj['cells']):
        if cell['cell_type'] != 'code': continue
        assert not cell.get('outputs'), (path, i)
        assert cell['execution_count'] is None
        source = ''.join(cell['source'])
        # Original notebooks use ordinary Python, not cell magics.
        ast.parse(source, filename=f'{path.name}:{i}')
        assert not re.search(r'(?:sk-|hf_)[A-Za-z0-9_-]{20,}', source)
        count += 1
    print('OK', path.relative_to(root))
print('Parsed code cells:', count)

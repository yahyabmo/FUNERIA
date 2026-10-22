from pathlib import Path
import ast


def test_small_importable_modules():
    root=Path(__file__).resolve().parents[1]/'src'
    for path in root.rglob('*.py'):
        source=path.read_text(encoding='utf-8')
        ast.parse(source,filename=str(path))
        assert len(source.splitlines())<=220, f'Module trop long : {path}'

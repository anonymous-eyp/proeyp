"""Read the server-style raw .txt directories or news JSON lists."""
import json
from pathlib import Path

def load_sources(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        files = sorted(p for p in path.glob('*.txt') if p.is_file())
        if not files:
            raise ValueError('No .txt source documents in directory')
        return [{'text': p.read_text(encoding='utf-8'), 'metadata': {'source': str(p)}} for p in files]
    if path.suffix.lower() == '.txt':
        return [{'text': path.read_text(encoding='utf-8'), 'metadata': {'source': str(path)}}]
    if path.suffix.lower() != '.json':
        raise ValueError('Use a .txt file, directory of .txt sources, or news/source JSON list')
    result = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result, list) or any(not isinstance(row, dict) for row in result):
        raise ValueError('Source JSON must be a list of source objects')
    for index, row in enumerate(result):
        if 'text' not in row and 'content' not in row:
            raise ValueError('QA/benchmark records are not raw sources: missing text/content')
        metadata = row.setdefault('metadata', {})
        metadata.setdefault('source', str(path))
        metadata.setdefault('news_index', index)
    return result

import json
from pathlib import Path

def metadata_by_id(reference_dir):
    """Lê somente os campos de identificação de cada JAMS, sem processar acordes."""
    output = {}
    for path in Path(reference_dir).glob('*.jams'):
        try:
            metadata = json.loads(path.read_text(encoding='utf-8'))['file_metadata']
            output[path.stem] = {'title': metadata.get('title'), 'artist': metadata.get('artist'),
                                 'release': metadata.get('release'),
                                 'song_id': (metadata.get('identifiers') or {}).get('echonest_song_id'),
                                 'error':None}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            output[path.stem] = {'error':f'{type(exc).__name__}: {exc}'}
    return output

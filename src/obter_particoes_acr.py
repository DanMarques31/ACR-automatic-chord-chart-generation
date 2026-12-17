"""Obtém somente arquivos públicos pequenos das partições, por revisão/hash."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from acr.partitions import verify_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=Path('configs/fontes-folds-chords1217.json'))
    parser.add_argument('--out', type=Path, default=Path('experimentos/saidas/folds-chords1217/fontes'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding='utf-8'))
    if not args.verify_only:
        for source in lock['sources']:
            for entry in source['files']:
                dest = args.out/source['directory']/entry['path']
                if not dest.resolve().is_relative_to(args.out.resolve()):
                    raise ValueError('Caminho fora do destino')
                if dest.exists():
                    if hashlib.sha256(dest.read_bytes()).hexdigest() != entry['sha256']:
                        raise ValueError('Arquivo existente diverge; não sobrescrito')
                    continue
                request = Request(entry['url'], headers={'User-Agent': 'TCC-reproducible-split-audit'})
                with urlopen(request, timeout=30) as response:
                    content = response.read(200001)
                if len(content) != entry['bytes'] or hashlib.sha256(content).hexdigest() != entry['sha256']:
                    raise ValueError('Tamanho/hash inesperado; download rejeitado')
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open('xb') as stream:
                    stream.write(content)
    verify_sources(args.out, lock)
    print('Fontes públicas conferidas pelo lock; nenhum áudio/checkpoint baixado.')


if __name__ == '__main__':
    main()

"""Avalia JSON de intervalos, sem ler áudio ou gerar predições."""
import argparse
import json
from pathlib import Path

from acr.dataset import sha256_file, write_json
from acr.evaluation import COMPARISONS, EvaluationConfig, EvaluationContext, aggregate_results, evaluate_intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON com lista recordings; ver docs/avaliador-acr.md')
    parser.add_argument('--out', type=Path, default=Path('experimentos/saidas/avaliacao-acr/report.json'))
    parser.add_argument('--projection', choices=('baseline25', 'quality169', 'quality169_v1', 'original'), default='baseline25')
    parser.add_argument('--comparison', choices=COMPARISONS, default='majmin')
    parser.add_argument('--partition-scheme', default='unspecified')
    parser.add_argument('--fold-id', default=None)
    parser.add_argument('--split', default='unspecified')
    args = parser.parse_args()
    if args.input.resolve() == args.out.resolve():
        parser.error('Saída não pode sobrescrever a entrada')
    if args.out.exists():
        parser.error('Saída já existe; escolha outro caminho para preservar resultados')
    digest = sha256_file(args.input)
    payload = json.loads(args.input.read_text(encoding='utf-8'))
    config = EvaluationConfig(args.projection, args.comparison)
    context = EvaluationContext(args.partition_scheme, args.fold_id, args.split)
    results = [evaluate_intervals(r['reference'], r['prediction'], r['audio_duration_s'],
                                 recording_id=r['id'], config=config,
                                 excluded_intervals=r.get('excluded_intervals', ()),
                                 integrity_valid=r.get('integrity_valid', True), context=context)
               for r in payload['recordings']]
    if sha256_file(args.input) != digest:
        raise ValueError('Entrada mudou durante a avaliação')
    output = {'input_sha256': digest,
              'code_sha256': {p.name: sha256_file(p) for p in
                              [Path(__file__), *sorted((Path(__file__).parent/'acr').glob('*.py'))]},
              'recordings': results, 'aggregate': aggregate_results(results)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, output)
    print(json.dumps(output['aggregate'], ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

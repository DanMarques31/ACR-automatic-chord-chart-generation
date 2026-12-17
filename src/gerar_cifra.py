"""Gera cifra a partir de eventos JSON, sem carregar modelos ou áudio."""
import argparse
import json
from pathlib import Path

from acr.chord_chart import prepare_chart, write_chart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entrada', type=Path, help='Lista JSON de eventos ou objeto com events, duration e metadata')
    parser.add_argument('--out', type=Path, required=True, help='Diretório de saída novo')
    args = parser.parse_args()
    try:
        data = json.loads(args.entrada.read_text(encoding='utf-8'))
        if isinstance(data, list):
            chart = prepare_chart(data)
        elif isinstance(data, dict):
            chart = prepare_chart(data['events'], data.get('duration'), data.get('metadata'))
        else:
            raise ValueError('Entrada deve ser lista ou objeto')
        chart = write_chart(chart, args.out)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f'Erro: {exc}\n')
    print(f"{len(chart['events'])} eventos; erro máximo ABC: {chart['abc_quantization']['max_abs_boundary_error_s']:.6f} s; saída: {args.out}")


if __name__ == '__main__':
    main()

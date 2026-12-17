"""Reconhece acordes em áudio externo e gera uma cifra temporal."""
import argparse
from pathlib import Path

from acr.chord_chart import prepare_chart, write_chart
from acr.external_inference import infer_audio, load_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('--model', required=True, choices=('cnn25', 'cnn169', 'btc25', 'btc169'))
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--cache-metadata', type=Path,
                        default=Path('experimentos/saidas/logcqt-fold0-cache-v1/complete.json'))
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise FileExistsError('Diretório de saída já existe; escolha outro')
        model, norm, classes, provenance = load_bundle(args.model, args.run, args.cache_metadata, args.device)
        events, audio_info = infer_audio(args.audio, model, norm, classes, provenance)
        chart = prepare_chart(events, audio_info['original_duration_s'],
                              {'audio': {'name': args.audio.name, **audio_info}, 'inference': provenance})
        result = write_chart(chart, args.out, allow_abc_failure=True)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f'Erro: {exc}\n')
    status = result['abc_export']
    if status['status'] != 'ok':
        parser.exit(2, f"JSON, CSV e TXT preservados em {args.out}; falha ABC: {status['message']}\n")
    print(f"{len(events)} eventos; modelo {args.model}; dispositivo {provenance['device']}; saída: {args.out}")


if __name__ == '__main__':
    main()

"""Validação e formatos que preservam os eventos temporais recebidos."""
import csv
import json
import math
from decimal import Decimal
from pathlib import Path

from .chord_symbols import present_chord


def prepare_chart(events, duration=None, metadata=None):
    if not isinstance(events, list) or not events:
        raise ValueError('Forneça uma lista não vazia de eventos')
    if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0):
        raise ValueError('Duração total inválida')
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError('Metadados devem ser um objeto JSON')
    result, gaps, previous = [], [], 0.0
    for i, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f'Evento {i}: esperado objeto')
        try:
            a, b = event['start_time'], event['end_time']
            if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in (a, b)):
                raise ValueError('tempos devem ser números finitos')
            if a < 0 or b <= a or a < previous:
                raise ValueError('intervalo inválido, fora de ordem ou sobreposto')
            if duration is not None and b > duration:
                raise ValueError('intervalo excede duração total')
            chord = present_chord(event['chord_str'])
        except (KeyError, ValueError) as exc:
            raise ValueError(f'Evento {i}: {exc}') from exc
        if a > previous:
            gaps.append({'start_time': previous, 'end_time': a, 'kind': 'unannotated'})
        result.append({'start_time': a, 'end_time': b, 'duration': b-a,
                       'chord_str': event['chord_str'], **chord})
        previous = b
    if duration is not None and previous < duration:
        gaps.append({'start_time': previous, 'end_time': duration, 'kind': 'unannotated'})
    return {'metadata': {'source': metadata or {}, 'duration_s': duration,
                         'presentation': 'posição fundamental; fundamental entre G3 e F#4; notas derivadas do rótulo, não transcritas do áudio',
                         'unknown': 'X desconhecido; lacunas não anotadas; N é ausência de acorde'},
            'events': result, 'gaps': gaps}


def write_chart(chart, directory, *, allow_abc_failure=False):
    """Não sobrescreve arquivos; opcionalmente preserva saídas se ABC falhar."""
    from .abc_export import export_abc
    try:
        abc, timing = export_abc(chart)
        abc_status = {'status': 'ok'}
    except ValueError as exc:
        if not allow_abc_failure:
            raise
        abc, timing = None, None
        abc_status = {'status': 'error', 'message': str(exc)}
    chart = {**chart, 'abc_quantization': timing, 'abc_export': abc_status}
    directory = Path(directory)
    names = ('cifra.json', 'cifra.csv', 'cifra.txt', 'cifra.abc')
    if any((directory / name).exists() for name in names):
        raise FileExistsError('Saída já existe; escolha outro diretório')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / names[0]).write_text(json.dumps(chart, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (directory / names[1]).open('w', encoding='utf-8', newline='') as handle:
        fields = ['start_time', 'end_time', 'duration', 'chord_str', 'chord_symbol', 'notes', 'pitches']
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for event in chart['events']:
            duration = Decimal(str(event['end_time'])) - Decimal(str(event['start_time']))
            writer.writerow({**event, 'duration': str(duration), 'notes': json.dumps(event['notes'], ensure_ascii=False),
                             'pitches': json.dumps(event['pitches'], ensure_ascii=False)})
    lines = ['Tempos em segundos; X = desconhecido, ? = sem anotação, N.C. = ausência de acorde.']
    items = sorted(chart['events'] + chart['gaps'], key=lambda x: x['start_time'])
    for item in items:
        lines.append(f"{item['start_time']} - {item['end_time']}    {item.get('chord_symbol', '? (sem anotação)')}")
    (directory / names[2]).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if abc is not None:
        (directory / names[3]).write_text(abc, encoding='utf-8')
    return chart

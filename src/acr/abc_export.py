"""ABC 2.1: grade temporal absoluta, sem estimar andamento ou compasso."""
import math
import re


def _abc_pitch(pitch):
    match = re.fullmatch(r'([A-G])([#b]*)(-?\d+)', pitch)
    if not match:
        raise ValueError('Nota com oitava inválida: ' + pitch)
    letter, accidental, octave = match.groups()
    octave = int(octave)
    # Explicitar bequadros evita propagação de acidentes do mesmo nome.
    prefix = accidental.replace('#', '^').replace('b', '_') or '='
    if octave >= 5:
        return prefix + letter.lower() + "'" * (octave - 5)
    return prefix + letter + ',' * (4 - octave)


def _parts(ticks):
    # Durações convencionais, no máximo uma semibreve; ligaduras preservam continuidade.
    while ticks:
        part = min(128, 1 << (ticks.bit_length() - 1))
        yield part
        ticks -= part


def export_abc(chart):
    events = sorted(chart['events'] + chart['gaps'], key=lambda e: e['start_time'])
    lines = ['%abc-2.1', 'X:1', 'T:Sequencia harmonica',
             'N:Tempo de referencia: semínima por segundo; nao e andamento estimado.',
             'N:Notas derivadas dos rotulos; X desconhecido; ? sem anotacao; N.C. ausencia de acorde.',
             'M:none', 'L:1/128', 'Q:1/4=60', 'K:none']
    tokens, errors = [], []
    for index, event in enumerate(events):
        a, b = event['start_time'], event['end_time']
        # Arredondamento ao tick mais próximo, empates para cima, em fronteiras absolutas.
        start, end = math.floor(a * 32 + .5), math.floor(b * 32 + .5)
        if end <= start:
            raise ValueError(f'Evento ou lacuna {index} desaparece na grade ABC de 1/32 s; saída recusada')
        errors.append({'start_time': a, 'end_time': b,
                       'abc_start_time': start/32, 'abc_end_time': end/32,
                       'start_error_s': start/32-a, 'end_error_s': end/32-b})
        symbol = event.get('chord_symbol', '?')
        pitches = event.get('pitches', [])
        body = '[' + ''.join(_abc_pitch(p) for p in pitches) + ']' if pitches else 'z'
        pieces = list(_parts(end-start))
        for i, ticks in enumerate(pieces):
            prefix = '"' + symbol + '"' if i == 0 else ''
            tie = '-' if pitches and i < len(pieces)-1 else ''
            tokens.append(prefix + body + str(ticks) + tie)
    # Quebras de linha sem barras artificiais de compasso.
    for offset in range(0, len(tokens), 8):
        lines.append(' '.join(tokens[offset:offset+8]))
    lines[-1] += ' |]'
    return '\n'.join(lines) + '\n', {
        'grid_seconds': 1/32, 'reference_quarter_note_seconds': 1,
        'rounding': 'fronteiras absolutas; empates para cima',
        'max_abs_boundary_error_s': max(max(abs(x['start_error_s']), abs(x['end_error_s'])) for x in errors),
        'boundaries': errors}

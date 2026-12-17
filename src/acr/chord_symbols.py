"""Apresentação de símbolos Harte de qualidade-base, sem alterar projeções."""
import re

from .labels import QUALITIES_169, structure_label

# Graus diatônicos e semitons relativos; ordem em posição fundamental.
QUALITIES = {
    'maj': ('', (1, 3, 5), (0, 4, 7)),
    'min': ('m', (1, 3, 5), (0, 3, 7)),
    'dim': ('dim', (1, 3, 5), (0, 3, 6)),
    'aug': ('aug', (1, 3, 5), (0, 4, 8)),
    'min6': ('m6', (1, 3, 5, 6), (0, 3, 7, 9)),
    'maj6': ('6', (1, 3, 5, 6), (0, 4, 7, 9)),
    'min7': ('m7', (1, 3, 5, 7), (0, 3, 7, 10)),
    'minmaj7': ('m(maj7)', (1, 3, 5, 7), (0, 3, 7, 11)),
    'maj7': ('maj7', (1, 3, 5, 7), (0, 4, 7, 11)),
    '7': ('7', (1, 3, 5, 7), (0, 4, 7, 10)),
    'dim7': ('dim7', (1, 3, 5, 7), (0, 3, 6, 9)),
    'hdim7': ('m7(b5)', (1, 3, 5, 7), (0, 3, 6, 10)),
    'sus2': ('sus2', (1, 2, 5), (0, 2, 7)),
    'sus4': ('sus4', (1, 4, 5), (0, 5, 7)),
}
assert set(QUALITIES) == set(QUALITIES_169)
LETTERS = 'CDEFGAB'
NATURAL = (0, 2, 4, 5, 7, 9, 11)


def present_chord(symbol):
    """Interpreta 169 classes e grafias equivalentes; rejeita perda de graus/baixo."""
    if not isinstance(symbol, str):
        raise ValueError('Rótulo deve ser texto')
    if symbol in ('N', 'X'):
        return {'chord_symbol': 'N.C.' if symbol == 'N' else 'X',
                'kind': 'no_chord' if symbol == 'N' else 'unknown',
                'notes': [], 'pitches': []}
    parsed = structure_label(symbol)
    if not parsed['parse_valid']:
        raise ValueError('Rótulo inválido: ' + symbol)
    quality = parsed['quality_shorthand']
    if quality not in QUALITIES or parsed['interval_tokens'] or parsed['bass_explicit']:
        raise ValueError('Acorde fora das qualidades-base ou com graus/baixo explícitos: ' + symbol)
    root = parsed['root_spelling']
    if not re.fullmatch(r'[A-G](?:#{1,2}|b{1,2})?', root):
        raise ValueError('Grafia de fundamental não suportada: ' + root)
    suffix, degrees, semitones = QUALITIES[quality]
    root_index = LETTERS.index(root[0])
    # G3 a F#4 inclusive; notas seguintes ascendem pelas distâncias da qualidade.
    root_midi = 55 + ((parsed['root_pc'] - 7) % 12)
    notes, pitches = [], []
    for degree, interval in zip(degrees, semitones):
        index = (root_index + degree - 1) % 7
        midi = root_midi + interval
        alteration = (midi - NATURAL[index]) % 12
        if alteration > 6:
            alteration -= 12
        if abs(alteration) > 2:
            raise ValueError('Grafia exige acidente superior a dobrado: ' + symbol)
        note = LETTERS[index] + ('#' * alteration if alteration > 0 else 'b' * -alteration)
        # Oitava escrita decorre da nota natural e de sua alteração, inclusive B# e Cb.
        octave = (midi - NATURAL[index] - alteration) // 12 - 1
        notes.append(note)
        pitches.append(f'{note}{octave}')
    return {'chord_symbol': root + suffix, 'kind': 'chord', 'notes': notes, 'pitches': pitches}

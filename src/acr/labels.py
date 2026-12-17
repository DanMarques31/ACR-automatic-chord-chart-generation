"""Estrutura simbólica sem substituir os rótulos originais."""
from functools import lru_cache

import mir_eval
import numpy as np

ROOTS = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')
POLICIES = ('triades_estritas', 'triade_completa', 'mir_eval_majmin')
PROJECTION_VERSION = 'triade-completa-v1'
CLASSES_25 = tuple(root + ':' + q for root in ROOTS for q in ('maj', 'min')) + ('N',)
QUALITIES_169 = ('min', 'maj', 'dim', 'aug', 'min6', 'maj6', 'min7',
                 'minmaj7', 'maj7', '7', 'dim7', 'hdim7', 'sus2', 'sus4')
CLASSES_169 = tuple(root + ':' + q for root in ROOTS for q in QUALITIES_169) + ('N',)
PROJECTION_169_LEGACY_VERSION = 'qualidade-base-169-v1'
PROJECTION_169_VERSION = 'qualidade-base-169-v2'
EXTENDED_169 = {'maj9': 'maj7', 'min9': 'min7', '9': '7',
                '11': '7', '13': '7',
                'min11': 'min7', 'maj13': 'maj7', 'min13': 'min7'}


@lru_cache(maxsize=None)
def structure_label(symbol):
    """Retém grafia, shorthand, graus e baixo; não define cabeças do modelo.

    Retorno deve ser tratado como somente leitura. Bitmaps do mir_eval seguem
    convenções do parser (incluem baixo/raiz implícitos), não notas observadas.
    """
    result = {'original_symbol': symbol, 'kind': symbol if symbol in ('N', 'X') else 'chord',
              'parse_valid': True, 'parser_version': mir_eval.__version__}
    if symbol in ('N', 'X'):
        return result
    try:
        root, quality, degrees, bass = mir_eval.chord.split(symbol, False)
        root_pc, bitmap, bass_relative = mir_eval.chord.encode(symbol, True)
        before_bass = symbol.split('/')[0]
        explicit_quality = before_bass.split(':', 1)[1].split('(', 1)[0] if ':' in before_bass else None
        result.update(root_spelling=root, root_pc=int(root_pc), quality_shorthand=quality,
                      quality_text_explicit=explicit_quality, interval_tokens=sorted(degrees),
                      additions=sorted(d for d in degrees if not d.startswith('*')),
                      omissions=sorted(d[1:] for d in degrees if d.startswith('*')),
                      bass_degree=bass, bass_explicit='/' in symbol,
                      bass_pc=int((root_pc + bass_relative) % 12),
                      parser_relative_pitch_classes=np.flatnonzero(bitmap).tolist(),
                      encoding_note='mir_eval encode(True): may insert root/bass; original syntax is authoritative')
    except (mir_eval.chord.InvalidChordException, ValueError, KeyError, TypeError) as exc:
        result.update(parse_valid=False, parse_error=str(exc))
    return result


@lru_cache(maxsize=None)
def map_label(label, policy='triade_completa'):
    """Projeção conservadora investigada; None é máscara, não N."""
    if policy not in POLICIES:
        raise ValueError('Política desconhecida')
    if label == 'N':
        return 'N', 'N_anotado'
    if label == 'X':
        return None, 'X'
    try:
        mir_eval.chord.encode(label, reduce_extended_chords=True)
        _, quality, degrees, _ = mir_eval.chord.split(label, True)
        root, bitmap, _ = mir_eval.chord.encode(label.split('/')[0], True)
    except (mir_eval.chord.InvalidChordException, ValueError, KeyError, TypeError):
        return None, 'sintaxe_nao_suportada'
    notes = set(np.flatnonzero(bitmap))
    if policy == 'mir_eval_majmin':
        if mir_eval.chord.majmin([label], [label])[0] < 0:
            return None, 'fora_dominio_mir_eval'
        _, bits, _ = mir_eval.chord.encode(label, False)
        return ROOTS[root] + (':maj' if bits[4] else ':min'), 'dominio_mir_eval'
    major, minor = {0, 4, 7} <= notes, {0, 3, 7} <= notes
    if '*1' in degrees:
        return None, 'fundamental_explicitamente_omitida'
    if major and minor:
        return None, 'ambiguo_duas_tercas'
    if not (major or minor):
        return None, 'sem_triade_maior_menor_completa'
    if degrees & {'b5', '#5'} or quality in {'aug', 'dim', 'dim7', 'hdim7'}:
        return None, 'ambiguo_quinta_alterada'
    triad = {0, 4, 7} if major else {0, 3, 7}
    if policy == 'triades_estritas' and notes != triad:
        return None, 'notas_adicionais'
    return ROOTS[root] + (':maj' if major else ':min'), (
        'triade_sem_notas_adicionais' if notes == triad else 'reducao_com_triade_completa')


@lru_cache(maxsize=None)
def map_label_169_v1(label):
    """Qualidade-base com perda explícita de baixo e graus; X é mascarado."""
    if label == 'N':
        return 'N', 'N_anotado'
    if label == 'X':
        return None, 'X'
    try:
        root_name, quality, degrees, bass = mir_eval.chord.split(label, True)
        root = mir_eval.chord.encode(label, True)[0]
        if root < 0 or quality not in QUALITIES_169:
            return None, 'qualidade_fora_vocabulario'
        reason = 'qualidade_base'
        if degrees or '/' in label:
            reason = 'qualidade_base_com_perda_graus_ou_baixo'
        return ROOTS[root] + ':' + quality, reason
    except (mir_eval.chord.InvalidChordException, ValueError, KeyError, TypeError):
        return None, 'sintaxe_nao_suportada'


@lru_cache(maxsize=None)
def map_label_169(label):
    """V2: preserva a qualidade declarada antes da redução de extensões."""
    if label == 'N':
        return 'N', 'N_anotado'
    if label == 'X':
        return None, 'X'
    try:
        _, quality, degrees, _ = mir_eval.chord.split(label, False)
        root = mir_eval.chord.encode(label, True)[0]  # valida grafia e graus
        target_quality = quality if quality in QUALITIES_169 else EXTENDED_169.get(quality)
        if root < 0 or target_quality is None:
            return None, 'qualidade_fora_vocabulario'
        reason = ('qualidade_base_com_perda_graus_ou_baixo'
                  if degrees or '/' in label or quality != target_quality else 'qualidade_base')
        return ROOTS[root] + ':' + target_quality, reason
    except (mir_eval.chord.InvalidChordException, ValueError, KeyError, TypeError):
        return None, 'sintaxe_nao_suportada'


def project_label(symbol, projection='original'):
    """Identidade estruturada ou baseline25; adicionar outros vocabulários aqui."""
    if projection == 'original':
        parsed = structure_label(symbol)
        if symbol == 'X':
            return None, 'X'
        return (symbol, 'original_valid') if parsed['parse_valid'] else (None, 'parse_error')
    if projection == 'baseline25':
        return map_label(symbol)
    if projection == 'quality169':
        return map_label_169(symbol)
    if projection == 'quality169_v1':
        return map_label_169_v1(symbol)
    raise ValueError('Projeção não implementada: ' + projection)

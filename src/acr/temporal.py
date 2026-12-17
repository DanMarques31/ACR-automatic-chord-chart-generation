"""Domínio temporal explícito: gaps, conflitos e referência semiaberta."""
from collections import defaultdict
import math

import numpy as np

from .labels import project_label, CLASSES_25, CLASSES_169


def timeline(events, duration, projection='original'):
    """Retorna segmentos de [0,D) e ocorrências sem editar os eventos de origem.

    A projeção só decide validade nesse vocabulário. Dois símbolos diferentes
    podem ser ambíguos no original e equivalentes para baseline25.
    """
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Duração de áudio inválida')
    changes, issues, targets = defaultdict(list), [], {}
    for i, event in enumerate(events):
        try:
            a, b = float(event['start_time']), float(event['end_time'])
        except (KeyError, ValueError, TypeError):
            issues.append({'event_index': i, 'reason': 'invalid_time'}); continue
        if not math.isfinite(a) or not math.isfinite(b):
            issues.append({'event_index': i, 'reason': 'nonfinite_time'}); continue
        if b <= a:
            issues.append({'event_index': i, 'reason': 'nonpositive_duration', 'duration_s': b-a}); continue
        if a < 0 or b > duration:
            issues.append({'event_index': i, 'reason': 'clipped_to_audio',
                           'start_original': a, 'end_original': b,
                           'removed_s': (b-a)-max(0., min(b, duration)-max(a, 0.))})
        a, b = max(a, 0.), min(b, duration)
        if b <= a:
            continue
        targets[i] = project_label(event['chord_str'], projection)
        changes[a].append((i, True)); changes[b].append((i, False))
    active, result = set(), []
    points = sorted(set(changes) | {0., duration})
    for j, a in enumerate(points[:-1]):
        for i, add in changes[a]:
            if add: active.add(i)
            else: active.discard(i)
        b = points[j+1]
        states = {targets[i][0] for i in active}
        valid = len(states) == 1 and None not in states
        if not active: reason = 'unannotated'
        elif len(states) > 1: reason = 'overlap_conflict'
        elif not valid: reason = '+'.join(sorted({targets[i][1] for i in active}))
        else: reason = 'valid'
        result.append({'start': a, 'end': b, 'valid': valid,
                       'target': next(iter(states)) if valid else None, 'reason': reason,
                       'source_indices': sorted(active),
                       'original_symbols': sorted({events[i]['chord_str'] for i in active})})
    return result, issues


def covered_seconds(segments):
    return math.fsum(s['end']-s['start'] for s in segments if s['valid'])


def frame_edges(times, duration):
    times = np.asarray(times, dtype=float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Centros devem ser finitos e estritamente crescentes')
    return np.clip(np.r_[0., (times[:-1]+times[1:])/2, duration], 0., duration)


def align_frames(events, duration, times, projections=('original', 'baseline25')):
    """Centros em intervalos [início,fim); máscaras originais e 25 separadas."""
    times = np.asarray(times, dtype=float)
    edges = frame_edges(times, duration)
    output = {'times_s': times, 'edges_s': edges}
    for projection in projections:
        segments, _ = timeline(events, duration, projection)
        starts = np.array([s['start'] for s in segments])
        indices = np.searchsorted(starts, times, side='right')-1
        valid, reasons, targets, source_indices = [], [], [], []
        for t, idx, left, right in zip(times, indices, edges[:-1], edges[1:]):
            if t < 0 or t >= duration or idx < 0 or right <= left:
                valid.append(False); reasons.append('outside_audio'); targets.append(''); source_indices.append(-1)
                continue
            segment = segments[idx]
            valid.append(segment['valid']); reasons.append(segment['reason'])
            if projection == 'original':
                symbols = segment['original_symbols']
                targets.append(symbols[0] if len(symbols) == 1 else '')
            else: targets.append(segment['target'] or '')
            source_indices.append(segment['source_indices'][0] if len(segment['source_indices']) == 1 else -1)
        output['valid_'+projection] = np.array(valid, dtype=bool)
        output['reason_'+projection] = np.array(reasons, dtype=str)
        output['symbol_'+projection] = np.array(targets, dtype=str)
        output['event_index_'+projection] = np.array(source_indices, dtype=np.int64)
    for projection, classes in (('baseline25', CLASSES_25), ('quality169', CLASSES_169), ('quality169_v1', CLASSES_169)):
        if projection in projections:
            indices = {symbol: i for i, symbol in enumerate(classes)}
            output['target_'+projection] = np.array([
                indices[s] if ok else -1
                for s, ok in zip(output['symbol_'+projection], output['valid_'+projection])], dtype=np.int64)
    boundaries = set()
    for event in events:
        for key in ('start_time', 'end_time'):
            try: value = float(event[key])
            except (TypeError, ValueError, KeyError): continue
            if math.isfinite(value) and 0 < value < duration: boundaries.add(value)
    boundaries = sorted(boundaries)
    boundaries = np.array(boundaries)
    output['cell_crosses_annotation_boundary'] = np.array([
        np.any((boundaries > a) & (boundaries < b)) for a, b in zip(edges[:-1], edges[1:])])
    return output

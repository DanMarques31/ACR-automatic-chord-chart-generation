"""Avaliação contínua; nenhuma fronteira ou máscara alimenta a predição.

WCSR-25-projetada é específica ao protocolo do projeto, não majmin sobre
referências originais. Ver docs/avaliador-acr.md para domínios e denominadores.
"""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
import math

import mir_eval

from .labels import CLASSES_25, CLASSES_169, PROJECTION_VERSION, PROJECTION_169_VERSION, PROJECTION_169_LEGACY_VERSION, structure_label, map_label
from .temporal import frame_edges, timeline

EVALUATOR_VERSION = 'continuous-wcsr-v1'
COMPARISONS = ('majmin', 'root', 'triads', 'tetrads', 'exact', 'common169')


@dataclass(frozen=True)
class EvaluationConfig:
    projection: str = 'baseline25'
    comparison: str = 'majmin'

    def __post_init__(self):
        if self.projection not in ('baseline25', 'quality169', 'quality169_v1', 'original'):
            raise ValueError('Projeção de avaliação desconhecida')
        if self.comparison not in COMPARISONS:
            raise ValueError('Comparação não implementada')
        if self.comparison == 'exact' and self.projection not in ('quality169', 'quality169_v1'):
            raise ValueError('Comparação exata é definida para quality169')
        if self.projection in ('quality169', 'quality169_v1') and self.comparison != 'exact':
            raise ValueError('Use comparação exata para quality169')
        if self.comparison == 'common169' and self.projection != 'baseline25':
            raise ValueError('Domínio comum requer baseline25')


@dataclass(frozen=True)
class EvaluationContext:
    """Identifica uma avaliação; não define nem executa partições/folds."""
    partition_scheme: str = 'unspecified'
    fold_id: str | None = None
    split: str = 'unspecified'

    def __post_init__(self):
        for value in (self.partition_scheme, self.split):
            if not isinstance(value, str) or not value:
                raise ValueError('Esquema e split devem ser identificados por strings')
        if self.fold_id is not None and (not isinstance(self.fold_id, str) or not self.fold_id):
            raise ValueError('fold_id deve ser string não vazia ou None')


def _bounds(event):
    try:
        a, b = float(event['start_time']), float(event['end_time'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Intervalo sem tempos válidos') from exc
    if not math.isfinite(a) or not math.isfinite(b) or b < a:
        raise ValueError('Tempos não finitos ou duração negativa')
    return a, b


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def _ratios(totals):
    return {
        'wcsr': _ratio(totals['correct_duration_s'], totals['evaluated_duration_s']),
        'wcsr_without_n': _ratio(totals['correct_without_n_s'], totals['evaluated_without_n_s']),
        'coverage_audio': _ratio(totals['evaluated_duration_s'], totals['audio_duration_s']),
        'coverage_annotated': _ratio(totals['evaluated_duration_s'], totals['annotated_duration_s']),
    }


def prediction_from_frames(times, labels, duration):
    """Reconstrói células por pontos médios, sem consultar a referência.

    Labels já decodificados pelo modelo. Não aceita centros fora do áudio.
    O chamador deve fornecer toda a grade: não é possível detectar truncamento
    apenas pelos centros; as células externas atingem 0 e a duração informada.
    """
    times, labels = list(times), list(labels)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Duração inválida')
    if len(times) != len(labels) or any(t < 0 or t >= duration for t in times):
        raise ValueError('Centros/rótulos incompatíveis com o áudio')
    edges = frame_edges(times, duration)
    result = []
    for a, b, label in zip(edges[:-1], edges[1:], labels):
        if b <= a:
            continue
        if result and result[-1]['chord_str'] == label:
            result[-1]['end_time'] = float(b)
        else:
            result.append({'start_time': float(a), 'end_time': float(b), 'chord_str': label})
    return result


def evaluate_intervals(reference, prediction, duration, *, recording_id,
                       config=None, excluded_intervals=(), integrity_valid=True,
                       return_segments=False, context=None):
    """Pontua [0,duration); gaps de predição são erros, nunca máscaras/N.

    Eventos têm start_time, end_time e chord_str. Exclusões de integridade têm
    start_time, end_time e reason. Entradas não são modificadas. Referências
    zero são registradas; tempos inválidos bloqueiam a execução.
    """
    config = config or EvaluationConfig()
    context = context or EvaluationContext()
    if not isinstance(recording_id, str) or not recording_id:
        raise ValueError('Identificador obrigatório')
    if not isinstance(integrity_valid, bool):
        raise ValueError('integrity_valid deve ser booleano')
    reference, prediction = list(reference), list(prediction)
    for event in reference:
        _bounds(event)
        if not isinstance(event.get('chord_str'), str):
            raise ValueError('Referência sem símbolo original')
    ref, reference_issues = timeline(reference, duration, config.projection)
    if config.comparison == 'exact':
        compare = lambda references, estimates: [float(references[0] == estimates[0])]
    elif config.comparison == 'common169':
        compare = lambda references, estimates: [float(references[0] == map_label(estimates[0])[0])]
    else:
        compare = getattr(mir_eval.chord, config.comparison)
    # Domínio é decidido somente pela referência, inclusive em modos futuros.
    domain = {label: float(compare([label], [label])[0]) >= 0
              for label in {s['target'] for s in ref if s['valid']}}
    pred, prediction_issues = [], []
    previous_end = -math.inf
    for index, event in enumerate(sorted(prediction, key=lambda e: _bounds(e)[0])):
        a, b = _bounds(event)
        label = event.get('chord_str')
        if b <= a or a < previous_end:
            raise ValueError('Predição com duração zero ou sobreposição')
        previous_end = b
        if not isinstance(label, str) or label == 'X':
            raise ValueError('Predição inválida; X não é uma saída pontuável')
        if config.projection == 'baseline25':
            valid = label in (CLASSES_169 if config.comparison == 'common169' else CLASSES_25)
        elif config.projection in ('quality169', 'quality169_v1'):
            valid = label in CLASSES_169
        else:
            valid = structure_label(label)['parse_valid']
        if not valid:
            raise ValueError('Predição fora do vocabulário/sintaxe: ' + label)
        if a < 0 or b > duration:
            prediction_issues.append({'event_index_sorted': index, 'reason': 'clipped_to_audio',
                                      'start_original': a, 'end_original': b})
        a, b = max(0., a), min(duration, b)
        if b > a:
            pred.append({'start': a, 'end': b, 'target': label})
    # Usa timeline também para a união de exclusões, sem dupla contagem.
    exclusions, reason_by_index = [], {}
    for i, event in enumerate(excluded_intervals):
        a, b = _bounds(event)
        reason = event.get('reason')
        if b <= a or not isinstance(reason, str) or not reason:
            raise ValueError('Exclusão deve ter duração positiva e motivo')
        exclusions.append({'start_time': a, 'end_time': b, 'chord_str': 'N'})
        reason_by_index[i] = reason
    excluded, exclusion_issues = timeline(exclusions, duration)
    boundaries = sorted({0., duration} | {s[k] for seq in (ref, pred, excluded)
                                         for s in seq for k in ('start', 'end')})
    ref_starts = [s['start'] for s in ref]
    pred_starts = [s['start'] for s in pred]
    exc_starts = [s['start'] for s in excluded]
    durations, segments = [], []
    annotated, without_n, correct_without_n, missing, correct = [], [], [], [], []
    masks = defaultdict(list)
    class_seconds = defaultdict(lambda: {'evaluated': [], 'correct': []})
    comparison_cache = {}
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        r = ref[bisect_right(ref_starts, a)-1]
        x = excluded[bisect_right(exc_starts, a)-1]
        j = bisect_right(pred_starts, a)-1
        p = pred[j] if j >= 0 and a < pred[j]['end'] else None
        weight = b-a
        if r['source_indices']:
            annotated.append(weight)
        if not integrity_valid:
            reason = 'integrity_recording'
        elif x['source_indices']:
            reason = 'integrity:' + '+'.join(sorted({reason_by_index[i] for i in x['source_indices']}))
        elif not r['valid']:
            if r['reason'] in ('unannotated', 'overlap_conflict', 'X'):
                reason = r['reason']
            else:
                reason = 'reference_excluded:' + r['reason']
        elif not domain[r['target']]:
            reason = 'metric_domain'
        else:
            reason = None
        score = None
        if reason is not None:
            masks[reason].append(weight)
        else:
            # Falta de previsão vale zero mesmo quando a referência é N.
            estimate = p['target'] if p else None
            pair = (r['target'], estimate)
            if pair not in comparison_cache:
                comparison_cache[pair] = float(compare([pair[0]], [pair[1]])[0]) if p else 0.
            score = comparison_cache[pair]
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Comparação excluiu um intervalo de referência já elegível')
            durations.append(weight)
            correct.append(weight*score)
            class_seconds[r['target']]['evaluated'].append(weight)
            class_seconds[r['target']]['correct'].append(weight*score)
            if p is None:
                missing.append(weight)
            if r['target'] != 'N':
                without_n.append(weight); correct_without_n.append(weight*score)
        if return_segments:
            segments.append({'start_time': a, 'end_time': b, 'reference': r['target'],
                             'original_symbols': r['original_symbols'],
                             'prediction': p['target'] if p else None,
                             'mask_reason': reason, 'comparison': score})
    mask_seconds = {k: math.fsum(v) for k, v in sorted(masks.items())}
    totals = {
        'audio_duration_s': float(duration), 'annotated_duration_s': math.fsum(annotated),
        'evaluated_duration_s': math.fsum(durations), 'correct_duration_s': math.fsum(correct),
        'masked_duration_s': math.fsum(mask_seconds.values()),
        'evaluated_without_n_s': math.fsum(without_n), 'correct_without_n_s': math.fsum(correct_without_n),
        'missing_prediction_evaluated_s': math.fsum(missing),
    }
    totals['annotated_masked_duration_s'] = totals['annotated_duration_s']-totals['evaluated_duration_s']
    totals['reference_n_evaluated_s'] = totals['evaluated_duration_s']-totals['evaluated_without_n_s']
    per_class = {}
    for label, values in sorted(class_seconds.items()):
        evaluated, matched = math.fsum(values['evaluated']), math.fsum(values['correct'])
        per_class[label] = {'evaluated_duration_s': evaluated, 'correct_duration_s': matched,
                            'recall': _ratio(matched, evaluated)}
    metric_name = ('WCSR-25-dominio-comum' if config.comparison == 'common169'
                   else 'WCSR-25-projetada' if config.projection == 'baseline25' and config.comparison == 'majmin'
                   else 'WCSR-169-projetada' if config.projection in ('quality169', 'quality169_v1')
                   else 'mir_eval-' + config.comparison + '-' + config.projection)
    result = {'recording_id': recording_id, 'evaluation_context': asdict(context), 'parameters': {
        'evaluator_version': EVALUATOR_VERSION, 'mir_eval_version': mir_eval.__version__,
        'metric_name': metric_name,
        'projection_version': (PROJECTION_VERSION if config.projection == 'baseline25'
                               else PROJECTION_169_VERSION if config.projection == 'quality169'
                               else PROJECTION_169_LEGACY_VERSION if config.projection == 'quality169_v1' else 'identity'),
        **asdict(config), 'missing_prediction': 'error', 'boundary_tolerance_s': 0.0,
        'include_n': True}, **totals, **_ratios(totals),
        'masked_by_reason_s': mask_seconds, 'per_class': per_class, 'reference_issues': reference_issues,
        'prediction_issues': prediction_issues, 'exclusion_issues': exclusion_issues}
    if return_segments:
        result['segments'] = segments
    return result


def evaluate_record(record, prediction, **kwargs):
    """Adaptador do manifesto derivado: respeita cenário principal/quarentena."""
    if record['quarantine'] is not None or (not record['eligible_primary'] and record['integrity_valid']):
        raise ValueError('Gravação inelegível no cenário principal')
    if record['audio_header'] is None:
        raise ValueError('Avaliação requer duração real conhecida')
    if 'evaluation_context' in record:
        context = EvaluationContext(**record['evaluation_context'])
        if 'context' in kwargs and kwargs['context'] != context:
            raise ValueError('Contexto solicitado diverge do manifesto do fold')
        kwargs['context'] = context
    return evaluate_intervals(record['annotations_original'], prediction,
                              record['audio_header']['duration'], recording_id=record['id'],
                              integrity_valid=record['integrity_valid'], **kwargs)


def aggregate_results(results):
    """Micro por segundos válidos e macro por gravação; zero domínio é None."""
    results = list(results)
    if len({r['recording_id'] for r in results}) != len(results):
        raise ValueError('Gravações repetidas na agregação')
    if results and any(r['parameters'] != results[0]['parameters'] for r in results):
        raise ValueError('Protocolos diferentes não podem ser agregados')
    if results and any(r['evaluation_context'] != results[0]['evaluation_context'] for r in results):
        raise ValueError('Esquemas, folds ou splits diferentes não podem ser agregados')
    return _aggregate(results)


def _aggregate(results):
    fields = ('audio_duration_s', 'annotated_duration_s', 'evaluated_duration_s',
              'correct_duration_s', 'masked_duration_s', 'evaluated_without_n_s',
              'correct_without_n_s', 'missing_prediction_evaluated_s',
              'annotated_masked_duration_s', 'reference_n_evaluated_s')
    totals = {key: math.fsum(r[key] for r in results) for key in fields}
    macro = {}
    for key in ('wcsr', 'wcsr_without_n', 'coverage_audio', 'coverage_annotated'):
        values = [r[key] for r in results if r[key] is not None]
        macro[key] = _ratio(math.fsum(values), len(values))
        macro[key+'_recordings'] = len(values)
    reasons = {k for r in results for k in r['masked_by_reason_s']}
    per_class = {}
    for label in sorted({k for r in results for k in r['per_class']}):
        supported = [r['per_class'][label] for r in results if label in r['per_class']]
        evaluated = math.fsum(s['evaluated_duration_s'] for s in supported)
        correct = math.fsum(s['correct_duration_s'] for s in supported)
        per_class[label] = {'evaluated_duration_s': evaluated, 'correct_duration_s': correct,
                            'recall': _ratio(correct, evaluated), 'recordings_with_support': len(supported)}
    return {'recordings': len(results), 'parameters': results[0]['parameters'] if results else None,
            'evaluation_context': results[0]['evaluation_context'] if results else None, 'per_class': per_class,
            **totals, 'micro': _ratios(totals), 'macro': macro,
            'zero_evaluated_recordings': sum(r['evaluated_duration_s'] == 0 for r in results),
            'masked_by_reason_s': {k: math.fsum(r['masked_by_reason_s'].get(k, 0.) for r in results)
                                   for k in sorted(reasons)}}


def aggregate_cross_validation(results, *, expected_by_fold=None):
    """Cinco testes out-of-fold, um resultado por ID; não executa experimentos."""
    results = list(results)
    contexts = [r['evaluation_context'] for r in results]
    if (not results or {c['fold_id'] for c in contexts} != {'0', '1', '2', '3', '4'}
            or {c['split'] for c in contexts} != {'test'}
            or len({c['partition_scheme'] for c in contexts}) != 1):
        raise ValueError('Requer cinco folds de teste do mesmo esquema')
    if len({r['recording_id'] for r in results}) != len(results):
        raise ValueError('Gravação repetida no teste out-of-fold')
    if expected_by_fold is not None:
        if set(expected_by_fold) != {'0', '1', '2', '3', '4'}:
            raise ValueError('Coorte esperada deve identificar cinco folds')
        for fold_id, ids in expected_by_fold.items():
            actual = {r['recording_id'] for r in results if r['evaluation_context']['fold_id'] == fold_id}
            if actual != set(ids):
                raise ValueError('Resultados não cobrem o teste elegível esperado do fold '+fold_id)
    folds = {str(i): aggregate_results([r for r in results if r['evaluation_context']['fold_id'] == str(i)])
             for i in range(5)}
    if any(r['parameters'] != results[0]['parameters'] for r in results):
        raise ValueError('Protocolos incompatíveis entre folds')
    global_result = _aggregate(results)
    global_result['evaluation_context'] = {'partition_scheme': contexts[0]['partition_scheme'],
                                           'fold_id': None, 'split': 'out_of_fold_test'}
    return {'folds': folds, 'out_of_fold': global_result,
            'expected_cohort_verified': expected_by_fold is not None,
            'statistical_note': 'Folds share training data; they are not independent replicates.'}

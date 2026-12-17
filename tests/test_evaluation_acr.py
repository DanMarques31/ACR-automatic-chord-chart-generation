"""Oráculos analíticos em segundos; nenhum dado do corpus é utilizado."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mir_eval
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from acr.evaluation import (EvaluationConfig, EvaluationContext, aggregate_results,
                            evaluate_intervals, evaluate_record, prediction_from_frames)


def events(*rows):
    return [{'start_time': a, 'end_time': b, 'chord_str': label} for a, b, label in rows]


def score(ref, pred, duration, **kwargs):
    return evaluate_intervals(ref, pred, duration, recording_id=kwargs.pop('recording_id', 'synthetic'), **kwargs)


class TesteAvaliacaoContinua(unittest.TestCase):
    def test_perfeita_e_totalmente_incorreta(self):
        ref = events((0, 1, 'C:7'), (1, 3, 'A:min'))
        good = score(ref, events((0, 1, 'C:maj'), (1, 3, 'A:min')), 3)
        bad = score(ref, events((0, 3, 'F#:maj')), 3)
        self.assertEqual(good['wcsr'], 1.)
        self.assertEqual(good['correct_duration_s'], 3)
        self.assertEqual(bad['wcsr'], 0.)
        self.assertEqual(bad['evaluated_duration_s'], 3)

    def test_troca_antecipada_e_atrasada(self):
        ref = events((0, 2, 'C:maj'), (2, 5, 'G:maj'))
        for change in (1., 3.):
            with self.subTest(change=change):
                out = score(ref, events((0, change, 'C:maj'), (change, 5, 'G:maj')), 5)
                self.assertAlmostEqual(out['wcsr'], float(Fraction(4, 5)))

    def test_duracoes_desiguais_nao_media_de_eventos(self):
        ref = events((0, 1, 'C:maj'), (1, 10, 'G:maj'))
        out = score(ref, events((0, .25, 'C:maj'), (.25, 10, 'A:min')), 10)
        self.assertAlmostEqual(out['correct_duration_s'], .25)
        self.assertAlmostEqual(out['wcsr'], float(Fraction(1, 40)))

    def test_n_incluido_e_complemento_sem_n(self):
        out = score(events((0, 2, 'N'), (2, 3, 'C:maj')), events((0, 3, 'N')), 3)
        self.assertAlmostEqual(out['wcsr'], float(Fraction(2, 3)))
        self.assertEqual(out['wcsr_without_n'], 0.)
        self.assertEqual(out['reference_n_evaluated_s'], 2)
        self.assertIsNone(score(events((0, 1, 'N')), events((0, 1, 'N')), 1)['wcsr_without_n'])

    def test_x_gap_vocabulario_e_coberturas(self):
        ref = events((0, 1, 'C:7'), (1, 2, 'X'), (3, 5, 'C:dim'), (5, 6, 'N'))
        out = score(ref, events((0, 6, 'C:maj')), 7, return_segments=True)
        self.assertEqual(out['annotated_duration_s'], 5)
        self.assertEqual(out['evaluated_duration_s'], 2)
        self.assertEqual(out['masked_duration_s'], 5)
        self.assertEqual(out['annotated_masked_duration_s'], 3)
        self.assertEqual(out['masked_by_reason_s']['X'], 1)
        self.assertEqual(out['masked_by_reason_s']['unannotated'], 2)
        self.assertAlmostEqual(out['coverage_audio'], float(Fraction(2, 7)))
        self.assertAlmostEqual(out['coverage_annotated'], float(Fraction(2, 5)))
        self.assertEqual(out['wcsr'], .5)
        masked = [s for s in out['segments'] if s['mask_reason'] is not None]
        self.assertTrue(all(s['comparison'] is None for s in masked))

    def test_fronteiras_numericas_sem_tolerancia(self):
        eps = 1e-9
        ref = events((0, 1, 'C:maj'), (1, 2, 'G:maj'))
        out = score(ref, events((0, 1+eps, 'C:maj'), (1+eps, 2, 'G:maj')), 2)
        self.assertAlmostEqual(out['wcsr'], 1-eps/2, places=15)
        gap = score(events((0, 1, 'C:maj'), (1+eps, 2, 'G:maj')),
                    events((0, 2, 'C:maj')), 2)
        self.assertAlmostEqual(gap['masked_duration_s'], eps, places=15)

    def test_predicao_curta_longa_vazia_e_gap_nao_viram_n(self):
        ref = events((0, 2, 'N'))
        short = score(ref, events((0, 1, 'N')), 3)
        self.assertEqual(short['wcsr'], .5)
        self.assertEqual(short['missing_prediction_evaluated_s'], 1)
        long = score(ref, events((-1, 5, 'N')), 3)
        self.assertEqual(long['wcsr'], 1.)
        self.assertEqual(len(long['prediction_issues']), 1)
        self.assertEqual(long['coverage_audio'], float(Fraction(2, 3)))
        self.assertEqual(score(ref, [], 3)['wcsr'], 0.)
        gap = score(ref, events((0, .5, 'N'), (1.5, 2, 'N')), 2)
        self.assertEqual(gap['wcsr'], .5)
        start = score(ref, events((1, 2, 'N')), 2)
        self.assertEqual(start['wcsr'], .5)

    def test_integridade_mascaras_sobrepostas_e_recorte(self):
        ref = events((-.5, 4, 'C:maj'))
        masks = [{'start_time': .5, 'end_time': 2, 'reason': 'review'},
                 {'start_time': 1, 'end_time': 2.5, 'reason': 'artifact'}]
        out = score(ref, events((0, 3, 'C:maj')), 3, excluded_intervals=masks)
        self.assertEqual(out['evaluated_duration_s'], 1)
        self.assertEqual(out['masked_duration_s'], 2)
        self.assertEqual(out['annotated_duration_s'], 3)
        self.assertEqual(out['wcsr'], 1.)
        self.assertEqual(out['reference_issues'][0]['removed_s'], 1.5)
        all_masked = score(ref, events((0, 3, 'C:maj')), 3, integrity_valid=False)
        self.assertEqual(all_masked['masked_by_reason_s'], {'integrity_recording': 3})
        self.assertIsNone(all_masked['wcsr'])

    def test_conflito_uniao_alvos_iguais_e_zero(self):
        ref = events((0, 2, 'C:7'), (1, 3, 'G:maj'), (3, 3, 'N'))
        out = score(ref, events((0, 3, 'C:maj')), 3)
        self.assertEqual(out['masked_by_reason_s']['overlap_conflict'], 1)
        self.assertEqual(out['evaluated_duration_s'], 2)
        self.assertEqual(out['wcsr'], .5)
        same = score(events((0, 2, 'C:7'), (1, 3, 'C:maj')), events((0, 3, 'C:maj')), 3)
        self.assertEqual(same['annotated_duration_s'], 3)
        self.assertEqual(same['evaluated_duration_s'], 3)

    def test_sem_dominio_none_e_entradas_preservadas(self):
        ref = events((0, 1, 'X'), (1, 2, 'C:dim'))
        before = copy.deepcopy(ref)
        out = score(ref, [], 3)
        self.assertEqual(ref, before)
        self.assertIsNone(out['wcsr'])
        self.assertEqual(out['coverage_audio'], 0)
        self.assertIsNone(score([], [], 3)['coverage_annotated'])
        self.assertIsNone(aggregate_results([])['micro']['wcsr'])

    def test_predicao_invalida_nunca_reduz_denominador(self):
        for label in ('X', 'C:dim', 'invalid', None):
            with self.subTest(label=label), self.assertRaises(ValueError):
                # Mesmo quando toda referência é mascarada, falha de saída não é ocultada.
                score(events((0, 2, 'X')), events((0, 2, label)), 2)
        for pred in (events((0, 0, 'N')), events((0, 2, 'N'), (1, 3, 'C:maj')),
                     events((0, float('nan'), 'N'))):
            with self.assertRaises(ValueError): score([], pred, 3)
        for ref in (events((2, 1, 'N')), events((0, float('inf'), 'N'))):
            with self.assertRaises(ValueError): score(ref, [], 3)

    def test_micro_macro_cobertura_e_classes(self):
        a = score(events((0, 1, 'C:maj')), events((0, 1, 'C:maj')), 10, recording_id='a')
        b = score(events((0, 9, 'A:min')), events((0, 9, 'C:maj')), 10, recording_id='b')
        z = score(events((0, 10, 'X')), [], 10, recording_id='z')
        out = aggregate_results([a, b, z])
        self.assertEqual(out['micro']['wcsr'], .1)
        self.assertEqual(out['macro']['wcsr'], .5)
        self.assertEqual(out['macro']['wcsr_recordings'], 2)
        self.assertEqual(out['zero_evaluated_recordings'], 1)
        self.assertAlmostEqual(out['micro']['coverage_audio'], float(Fraction(1, 3)))
        self.assertEqual(out['micro']['coverage_annotated'], .5)
        self.assertEqual(out['per_class']['A:min']['evaluated_duration_s'], 9)
        self.assertEqual(out['per_class']['C:maj']['recall'], 1)
        self.assertEqual(out['per_class']['C:maj']['recordings_with_support'], 1)


class TesteCompatibilidadeIntegracao(unittest.TestCase):
    def test_mir_eval_majmin_intervalos_completos(self):
        ref = events((0, 1, 'C:maj'), (1, 3, 'G:maj'), (3, 4, 'N'))
        pred = events((0, 2, 'C:maj'), (2, 4, 'G:maj'))
        # Interseções calculadas à mão: 4 trechos de 1 s, dois acertos.
        expected = .5
        ri = np.array([[e['start_time'], e['end_time']] for e in ref])
        pi = np.array([[e['start_time'], e['end_time']] for e in pred])
        intervals, r, p = mir_eval.util.merge_labeled_intervals(
            ri, [e['chord_str'] for e in ref], pi, [e['chord_str'] for e in pred])
        direct = mir_eval.chord.weighted_accuracy(mir_eval.chord.majmin(r, p), np.diff(intervals).ravel())
        self.assertEqual(direct, expected)
        self.assertEqual(score(ref, pred, 4)['wcsr'], expected)

    def test_dominios_projetado_e_nativo_diferentes(self):
        ref = events((0, 2, 'C:maj(2)'), (2, 3, 'C:7(#9)'))
        pred = events((0, 2, 'C:maj'), (2, 3, 'D:maj'))
        reduced = score(ref, pred, 3)
        native = score(ref, pred, 3, config=EvaluationConfig('original', 'majmin'))
        self.assertEqual(reduced['evaluated_duration_s'], 2)
        self.assertEqual(reduced['wcsr'], 1)
        self.assertEqual(native['evaluated_duration_s'], 1)
        self.assertEqual(native['wcsr'], 0)
        direct = mir_eval.chord.weighted_accuracy(
            mir_eval.chord.majmin(['C:maj(2)', 'C:7(#9)'], ['C:maj', 'D:maj']), np.array([2., 1.]))
        self.assertEqual(native['wcsr'], direct)
        self.assertNotEqual(reduced['parameters']['metric_name'], native['parameters']['metric_name'])

    def test_mir_eval_padding_n_difere_da_predicao_ausente(self):
        intervals, labels = mir_eval.util.adjust_intervals(np.array([[0., 1.]]), ['N'], 0, 2, 'N', 'N')
        standard = mir_eval.chord.weighted_accuracy(mir_eval.chord.majmin(['N', 'N'], labels),
                                                   np.diff(intervals).ravel())
        self.assertEqual(standard, 1)
        self.assertEqual(score(events((0, 2, 'N')), events((0, 1, 'N')), 2)['wcsr'], .5)

    def test_original_root_triads_e_vocabulario_amplo(self):
        ref, pred = events((0, 2, 'C:dim')), events((0, 2, 'C:maj'))
        self.assertIsNone(score(ref, pred, 2)['wcsr'])
        for comparison, expected in [('root', 1), ('triads', 0), ('tetrads', 0)]:
            out = score(ref, pred, 2, config=EvaluationConfig('original', comparison))
            self.assertEqual(out['evaluated_duration_s'], 2)
            self.assertEqual(out['wcsr'], expected)

    def test_mascaras_equivalentes_a_weighted_accuracy(self):
        # Pesos [1,1,1] e comparações [1,-1,0]: domínio de 2 s, WCSR=1/2.
        direct = mir_eval.chord.weighted_accuracy(np.array([1., -1., 0.]), np.ones(3))
        ref = events((0, 1, 'C:maj'), (1, 2, 'X'), (2, 3, 'G:maj'))
        self.assertEqual(score(ref, events((0, 3, 'C:maj')), 3)['wcsr'], direct)

    def test_folds_protocolos_e_ids_nao_se_misturam(self):
        ref = events((0, 1, 'C:maj'))
        a = score(ref, ref, 1, context=EvaluationContext('future-groups-v1', '0', 'validation'))
        b = score(ref, ref, 1, recording_id='other', context=EvaluationContext('future-groups-v1', '1', 'validation'))
        with self.assertRaises(ValueError): aggregate_results([a, b])
        with self.assertRaises(ValueError): aggregate_results([a, a])
        c = score(ref, ref, 1, recording_id='other', config=EvaluationConfig('original'))
        with self.assertRaises(ValueError): aggregate_results([a, c])
        self.assertEqual(aggregate_results([a])['evaluation_context']['fold_id'], '0')

    def test_adaptadores_frames_e_manifesto(self):
        pred = prediction_from_frames([0, .4, .8], ['C:maj', 'C:maj', 'A:min'], 1)
        self.assertEqual(len(pred), 2)
        self.assertAlmostEqual(pred[0]['end_time'], .6)
        ref = events((0, .6, 'C:maj'), (.6, 1, 'A:min'))
        record = {'id': 'synthetic', 'annotations_original': ref, 'audio_header': {'duration': 1},
                  'quarantine': None, 'eligible_primary': True, 'integrity_valid': True}
        self.assertAlmostEqual(evaluate_record(record, pred)['wcsr'], 1)
        record['quarantine'] = {'reason': 'synthetic'}
        with self.assertRaises(ValueError): evaluate_record(record, pred)
        with self.assertRaises(ValueError): prediction_from_frames([0, 1], ['N', 'N'], 1)

    def test_cli_reproduzivel_sem_corpus_e_preserva_entrada(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'input.json'; output = root/'report.json'
            ref = events((0, 1, 'C:maj'))
            payload = json.dumps({'recordings': [{'id': 'synthetic', 'audio_duration_s': 1,
                                                  'reference': ref, 'prediction': ref}]})
            source.write_text(payload, encoding='utf-8')
            args = [sys.executable, str(ROOT/'src/avaliar_acr.py'), str(source), '--out', str(output),
                    '--partition-scheme', 'synthetic-v1', '--split', 'development']
            run = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(result['aggregate']['micro']['wcsr'], 1)
            self.assertEqual(source.read_text(encoding='utf-8'), payload)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()

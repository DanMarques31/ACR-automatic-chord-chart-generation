import csv
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import mir_eval
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from acr.abc_export import export_abc
from acr.chord_chart import prepare_chart, write_chart
from acr.chord_symbols import present_chord
from acr.labels import CLASSES_25, CLASSES_169


class ChordChartTests(unittest.TestCase):
    def test_all_classes_against_mir_eval(self):
        self.assertTrue(set(CLASSES_25) <= set(CLASSES_169))
        for symbol in CLASSES_169:
            with self.subTest(symbol=symbol):
                actual = present_chord(symbol)
                if symbol == 'N':
                    self.assertEqual(actual['notes'], [])
                    continue
                root, bitmap, _ = mir_eval.chord.encode(symbol)
                pitch_classes = []
                for pitch in actual['pitches']:
                    m = re.fullmatch(r'([A-G])([#b]*)(-?\d+)', pitch)
                    note, accidentals, octave = m.groups()
                    natural = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[note]
                    midi = (int(octave)+1)*12 + natural + accidentals.count('#') - accidentals.count('b')
                    pitch_classes.append((midi-root) % 12)
                self.assertEqual(set(pitch_classes), set(np.flatnonzero(bitmap)))
                self.assertTrue(55 <= (int(re.search(r'-?\d+$', actual['pitches'][0]).group()) + 1)*12 +
                                dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[actual['pitches'][0][0]] +
                                actual['pitches'][0].count('#') - actual['pitches'][0].count('b') <= 66)

    def test_spelling(self):
        cases = {'C:maj':['C','E','G'], 'A:min7':['A','C','E','G'],
                 'C#:maj':['C#','E#','G#'], 'Eb:min':['Eb','Gb','Bb'],
                 'C:dim7':['C','Eb','Gb','Bbb'], 'C:hdim7':['C','Eb','Gb','Bb']}
        for symbol, notes in cases.items():
            self.assertEqual(present_chord(symbol)['notes'], notes)
        self.assertEqual(present_chord('A:min')['pitches'], ['A3','C4','E4'])
        self.assertEqual(present_chord('X')['kind'], 'unknown')
        self.assertEqual(present_chord('N')['chord_symbol'], 'N.C.')
        for invalid in ('garbage', 'C:maj/3', 'C:maj(9)', 'C:9'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                present_chord(invalid)

    def test_temporal_validation(self):
        def e(a, b, label='C:maj'):
            return {'start_time':a, 'end_time':b, 'chord_str':label}
        for events in ([e(1,0)], [e(0,1),e(.5,2)], [e(1,2),e(0,1)],
                       [e(0,math.inf)], [e(0,0)], [e(-1,1)], [e(0,1,'invalid')]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                prepare_chart(events)
        with self.assertRaises(ValueError):
            prepare_chart([e(0,2)], duration=1)
        chart = prepare_chart([e(.25,1),e(1.5,2,'X')], duration=3)
        self.assertEqual([(x['start_time'], x['end_time']) for x in chart['gaps']], [(0,.25),(1,1.5),(2,3)])
        self.assertEqual(chart['events'][1]['kind'], 'unknown')

    def test_outputs_preserve_times_and_gaps(self):
        events = [{'start_time':.02,'end_time':1.23456789,'chord_str':'C#:maj'},
                  {'start_time':1.3,'end_time':2.45,'chord_str':'N'},
                  {'start_time':2.45,'end_time':3.5,'chord_str':'X'}]
        chart = prepare_chart(events, 4, {'model':'sintético'})
        with tempfile.TemporaryDirectory() as folder:
            result = write_chart(chart, folder)
            saved = json.loads((Path(folder)/'cifra.json').read_text(encoding='utf8'))
            self.assertEqual([e['end_time'] for e in saved['events']], [e['end_time'] for e in events])
            with (Path(folder)/'cifra.csv').open(encoding='utf8', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(float(rows[0]['end_time']), 1.23456789)
            self.assertEqual(json.loads(rows[0]['notes']), ['C#','E#','G#'])
            text = (Path(folder)/'cifra.txt').read_text(encoding='utf8')
            self.assertIn('1.23456789', text)
            self.assertIn('? (sem anotação)', text)
            self.assertIn('N.C.', text)
            self.assertLessEqual(result['abc_quantization']['max_abs_boundary_error_s'], 1/64 + 1e-12)
            with self.assertRaises(FileExistsError):
                write_chart(chart, folder)

    def test_quantization_short_and_long(self):
        event = lambda a,b: {'start_time':a,'end_time':b,'chord_str':'C:maj'}
        with self.assertRaisesRegex(ValueError, 'desaparece'):
            export_abc(prepare_chart([event(0,.001)]))
        abc, timing = export_abc(prepare_chart([event(0,17.34375)]))
        self.assertIn('-', abc)
        self.assertEqual(timing['boundaries'][0]['abc_end_time'], 17.34375)
        self.assertIn('M:none', abc)

    def test_cli_synthetic(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            inp = Path(folder)/'input.json'
            inp.write_text(json.dumps([{'start_time':0,'end_time':2,'chord_str':'A:min'}]), encoding='utf8')
            run = subprocess.run([sys.executable, str(root/'src/gerar_cifra.py'), str(inp), '--out', str(Path(folder)/'output')], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('"Am"', (Path(folder)/'output/cifra.abc').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()

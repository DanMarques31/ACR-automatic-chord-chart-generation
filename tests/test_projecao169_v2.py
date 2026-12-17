import sys
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from acr.labels import ROOTS, QUALITIES_169, EXTENDED_169, map_label_169, map_label_169_v1, map_label
from acr.evaluation import EvaluationConfig, evaluate_intervals
from acr.logcqt_experiment import Windows, check_cache, prepare_targets


class ProjectionV2(unittest.TestCase):
    def test_all_qualities_and_roots(self):
        for root in ROOTS:
            for quality in QUALITIES_169:
                label = root + ':' + quality
                self.assertEqual(map_label_169(label)[0], label)

    def test_extensions_and_historical_difference(self):
        for quality, reduced in EXTENDED_169.items():
            label = 'C:' + quality
            self.assertEqual(map_label_169(label)[0], 'C:' + reduced)
            self.assertEqual(map_label_169_v1(label)[0], 'C:' + reduced)
        self.assertEqual(map_label_169('C:minmaj7')[0], 'C:minmaj7')
        self.assertEqual(map_label_169_v1('C:minmaj7')[0], 'C:min')

    def test_details_specials_and_common25(self):
        for label, target in [('Eb:7(#9)', 'Eb:7'), ('C:maj/3', 'C:maj'),
                              ('C:7(*5)', 'C:7'), ('A:maj(*3)', 'A:maj')]:
            self.assertEqual(map_label_169(label)[0], target)
        self.assertIsNone(map_label_169('C:5')[0]); self.assertIsNone(map_label_169('X')[0])
        self.assertIsNone(map_label_169('not a chord')[0]); self.assertEqual(map_label_169('N')[0], 'N')
        self.assertEqual(map_label('C:minmaj7')[0], 'C:min')
        ref = [{'start_time': 0., 'end_time': 1., 'chord_str': 'C:minmaj7'}]
        pred = [{'start_time': 0., 'end_time': 1., 'chord_str': 'C:minmaj7'}]
        own = evaluate_intervals(ref, pred, 1., recording_id='synthetic', config=EvaluationConfig('quality169', 'exact'))
        common = evaluate_intervals(ref, pred, 1., recording_id='synthetic', config=EvaluationConfig('baseline25', 'common169'))
        self.assertEqual(own['wcsr'], 1.); self.assertEqual(common['wcsr'], 1.)

    def test_cache_legado_recusado(self):
        import json
        from dataclasses import asdict
        from acr.logcqt_experiment import FEATURES, MANIFEST_HASH
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'complete.json').write_text(json.dumps({'manifest_sha256':MANIFEST_HASH, 'features':asdict(FEATURES)}), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'legados'):
                check_cache({'train':[], 'val':[]}, root, 'quality169')
            f=root/'row'; f.mkdir(); (f/'metadata.json').write_text('{"frames": 4}', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'incompatíveis'):
                Windows([{'id':'row'}], root, 'quality169', {'mean':0, 'std':1})

    def test_alvos_v2_separados_e_integridade(self):
        import json
        import numpy as np
        from dataclasses import asdict
        from acr.dataset import sha256_file
        from acr.logcqt_experiment import FEATURES, MANIFEST_HASH
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)/'cache'; base.mkdir(); folder=base/'r'; folder.mkdir()
            audio=Path(d)/'identidade.bin'; audio.write_bytes(b'synthetic')
            np.save(folder/'times_s.npy', np.array([0., .1, .2]))
            np.save(folder/'log_cqt.npy', np.ones((144,3),dtype=np.float32))
            meta={'id':'r','split':'train','features':asdict(FEATURES),'duration':.3,'frames':3,
                  'audio_sha256':sha256_file(audio),'files_sha256':{}}
            (folder/'metadata.json').write_text(json.dumps(meta),encoding='utf8')
            (base/'complete.json').write_text(json.dumps({'manifest_sha256':MANIFEST_HASH,'features':asdict(FEATURES)}),encoding='utf8')
            row={'id':'r','audio_path':str(audio),'audio_header':{'duration':.3},
                 'evaluation_context':{'split':'train'},'annotations_original':[{'start_time':0.,'end_time':.3,'chord_str':'C:minmaj7'}]}
            rows={'train':[row],'val':[]}; out=Path(d)/'targets'
            prepare_targets(rows,base,out)
            check_cache(rows,base,'quality169',out)
            data=Windows([row],base,'quality169',{'mean':0,'std':1},targets_root=out)
            self.assertEqual(data.get('r')['target_quality169'].tolist(), [7,7,7]); data.close()
            (out/'r'/'target_quality169.npy').write_bytes(b'corrompido')
            with self.assertRaisesRegex(ValueError,'alterados'):
                check_cache(rows,base,'quality169',out)


if __name__ == '__main__': unittest.main()

"""Avaliação dos checkpoints definitivos com caminhos explícitos."""
import argparse
import atexit
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from acr.dataset import sha256_file
from acr.evaluation import EvaluationConfig, aggregate_results, aggregate_cross_validation, evaluate_record
from acr.external_inference import load_bundle
from acr.labels import CLASSES_25, CLASSES_169, map_label
from acr.logcqt_experiment import predict

MODELS = ('cnn25', 'cnn169', 'btc25', 'btc169')
SCHEME = 'chordformer-77bec513-guarded-v1'
ROOT = Path('experimentos/saidas').resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def serialized(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(serialized(value))
    os.replace(temp, path)


def manifest_rows(path, fold, split):
    rows = []
    with Path(path).open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            context = row['evaluation_context']
            if context['fold_id'] != str(fold) or context['partition_scheme'] != SCHEME:
                raise ValueError('Contexto incorreto no manifesto')
            if context['split'] == split and row['eligible_primary']:
                if row['quarantine'] is not None or not row['integrity_valid']:
                    raise ValueError('Elegibilidade inconsistente')
                rows.append(row)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Coorte vazia ou com identificadores repetidos')
    return rows


def score_record(row, prediction, own_projection):
    own_cfg = EvaluationConfig(own_projection, 'exact' if own_projection == 'quality169' else 'majmin')
    common_cfg = EvaluationConfig('baseline25', 'common169')
    output = {}
    for name, config in (('own', own_cfg), ('common25', common_cfg)):
        report = evaluate_record(row, prediction, config=config, return_segments=True)
        confusion, quality, predicted = defaultdict(float), defaultdict(lambda: [0., 0.]), defaultdict(float)
        for seg in report.pop('segments'):
            if seg['mask_reason'] is not None:
                continue
            duration = seg['end_time']-seg['start_time']
            ref, pred = seg['reference'], seg['prediction']
            projected = map_label(pred)[0] if name == 'common25' and pred is not None else pred
            confusion[ref+'|'+(projected or '__UNMAPPABLE__')] += duration
            predicted[projected or '__UNMAPPABLE__'] += duration
            quality_ref = ref.split(':', 1)[1] if ':' in ref else ref
            quality_pred = projected.split(':', 1)[1] if projected and ':' in projected else projected
            quality[quality_ref][0] += duration
            if quality_ref == quality_pred:
                quality[quality_ref][1] += duration
        output[name] = {'metrics': report, 'confusion_s': dict(confusion), 'predicted_s': dict(predicted),
                        'quality_s': dict(quality)}
    return output


def validate_existing(path, fingerprint):
    saved = read(path)
    payload = saved['payload']
    if saved['sha256'] != hashlib.sha256(serialized(payload)).hexdigest() or payload['fingerprint'] != fingerprint:
        raise ValueError('Artefato existente incompatível ou corrompido: '+str(path))
    return payload


def compare_validation(actual, expected, tolerance=1e-8):
    """Exige igualdade por gravação dos denominadores e acertos registrados."""
    for key in ('audio_duration_s', 'annotated_duration_s', 'evaluated_duration_s',
                'correct_duration_s', 'evaluated_without_n_s', 'correct_without_n_s', 'masked_duration_s'):
        if abs(actual[key]-expected[key]) > tolerance:
            raise ValueError('Validação divergente em '+actual['recording_id']+': '+key)


def main():
    p=argparse.ArgumentParser(description='Avaliação contínua com os checkpoints definitivos')
    p.add_argument('--manifests',type=Path,required=True);p.add_argument('--prep',type=Path,required=True)
    p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('val','test'),required=True)
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError('Use uma saída nova')
    index=read(a.prep/'acoustic-index.json')['recordings']
    reports={name:{d:[] for d in ('own','common25')} for name in a.models}
    for fold in a.folds:
        rows=manifest_rows(a.manifests/f'fold{fold}.jsonl',fold,a.split)
        for name in a.models:
            run=a.runs/name/f'fold{fold}'; model,norm,classes,provenance=load_bundle(name,run,None,'auto')
            cfg=read(run/'config.json')
            if cfg['manifest_sha256']!=sha256_file(a.manifests/f'fold{fold}.jsonl'):raise ValueError('Manifesto incompatível')
            for row in rows:
                path=Path(index[row['id']]['path'])
                data={k:np.load(path/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in ('log_cqt','times_s')}
                for filename,key in (('log_cqt.npy','feature_sha256'),('times_s.npy','times_sha256')):
                    if sha256_file(path/filename)!=index[row['id']][key]: raise ValueError('Cache incompatível')
                pred=predict(model,{'audio_header':row['audio_header']},data,norm,classes,core=108,batch_size=16)
                for v in data.values():v._mmap.close()
                scores=score_record(row,pred,cfg['projection'])
                for domain in scores:reports[name][domain].append(scores[domain]['metrics'])
                atomic_json(a.out/name/f'fold{fold}'/(row['id']+'.json'),{'prediction':pred,'metrics':scores,'provenance':provenance})

    summaries={}
    for name,domains in reports.items():
        summaries[name]={}
        for domain,rs in domains.items():
            if a.split=='test' and set(a.folds)==set(range(5)):
                summaries[name][domain]=aggregate_cross_validation(rs)
            else:
                summaries[name][domain]={str(f):aggregate_results([r for r in rs if r['evaluation_context']['fold_id']==str(f)]) for f in a.folds}
    atomic_json(a.out/'resumo.json',summaries)


if __name__=='__main__':main()

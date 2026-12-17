"""Prepara treino/validação de cinco folds, sem treinamento ou avaliação de teste."""
import argparse
import hashlib
from dataclasses import asdict
import json
import time
from pathlib import Path

import numpy as np

from acr.dataset import sha256_file
from acr.features import LogCQTConfig, extract_log_cqt, read_audio
from acr.labels import CLASSES_25, CLASSES_169, PROJECTION_VERSION, PROJECTION_169_VERSION
from acr.logcqt_experiment import SCHEME
from acr.supervised_data import load_development_records
from acr.temporal import timeline
from acr.partitions import training_scope


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


def create_targets(row, times, projection, classes):
    segments, _ = timeline(row['annotations_original'], row['audio_header']['duration'], projection)
    starts = np.asarray([s['start'] for s in segments])
    indexes = np.searchsorted(starts, times, side='right') - 1
    inside = (indexes >= 0) & (times < row['audio_header']['duration'])
    mapping = {c: i for i, c in enumerate(classes)}
    lookup = np.asarray([mapping[s['target']] if s['valid'] else -1 for s in segments], dtype=np.int64)
    target = np.full(len(times), -1, dtype=np.int64)
    target[inside] = lookup[indexes[inside]]
    return target, target >= 0


def target_manifest_digest(fold_dir):
    """Resumo dos metadados, que por sua vez fixam hashes de todos os alvos."""
    fold_dir = Path(fold_dir)
    entries = [(str(path.relative_to(fold_dir)).replace('\\', '/'), sha256_file(path))
               for split in ('train', 'val') for path in (fold_dir/split).glob('*/metadata.json')]
    return hashlib.sha256(json.dumps(sorted(entries),separators=(',',':')).encode()).hexdigest()


def run(manifests, legacy, dest):
    manifests, legacy, dest = Path(manifests), Path(legacy), Path(dest)
    if dest.exists(): raise FileExistsError('Destino existe; não sobrescrever')
    cfg = asdict(LogCQTConfig())
    folds = {i: load_development_records(manifests/f'fold{i}.jsonl', SCHEME, i) for i in range(5)}
    unique = {}
    for split in folds.values():
        for row in split['train']+split['val']:
            previous=unique.setdefault(row['id'], row)
            if (previous['audio_path'] != row['audio_path'] or previous['audio_header'] != row['audio_header']
                    or previous['annotations_original'] != row['annotations_original']):
                raise ValueError('Gravação ou anotações variam entre folds: '+row['id'])
    dest.mkdir(parents=True)
    (dest/'acoustic').mkdir()
    index, reused, generated = {}, 0, 0
    started = time.perf_counter()
    for i, (ident, row) in enumerate(sorted(unique.items()), 1):
        old = legacy/ident
        target = old if (old/'metadata.json').exists() else dest/'acoustic'/ident
        if target == old:
            meta = json.loads((old/'metadata.json').read_text(encoding='utf8'))
            if meta['features'] != cfg or meta['duration'] != row['audio_header']['duration']:
                raise ValueError('Cache legado incompatível: '+ident)
            if sha256_file(row['audio_path']) != meta['audio_sha256']:
                raise ValueError('Áudio divergente do cache legado: '+ident)
            for name in ('times_s','log_cqt'):
                if sha256_file(old/(name+'.npy')) != meta['files_sha256'][name]:
                    raise ValueError('Hash acústico divergente: '+ident)
            reused += 1
        else:
            before = sha256_file(row['audio_path'])
            audio, info = read_audio(row['audio_path'], cfg['sample_rate'])
            if abs(info['original_duration_s']-row['audio_header']['duration']) > 1e-9:
                raise ValueError('Duração divergente: '+ident)
            data = extract_log_cqt(audio, LogCQTConfig()); del audio
            if sha256_file(row['audio_path']) != before: raise ValueError('Áudio modificado: '+ident)
            target.mkdir()
            for name in ('times_s','log_cqt'): np.save(target/(name+'.npy'), data[name], allow_pickle=False)
            meta = {'id':ident,'features':cfg,'duration':info['original_duration_s'],
                    'audio_sha256':before,'frames':len(data['times_s']),
                    'files_sha256':{k:sha256_file(target/(k+'.npy')) for k in ('times_s','log_cqt')}}
            write_json(target/'metadata.json', meta); generated += 1
        x = np.load(target/'log_cqt.npy', mmap_mode='r', allow_pickle=False)
        times = np.load(target/'times_s.npy', mmap_mode='r', allow_pickle=False)
        if x.shape != (144, len(times)) or len(times) != meta['frames'] or not np.isfinite(x).all():
            raise ValueError('Dimensões/features inválidas: '+ident)
        expected = np.arange(len(times))*cfg['hop']/cfg['sample_rate']
        if not np.array_equal(times, expected): raise ValueError('Grade divergente: '+ident)
        index[ident] = {'path':str(target.resolve()), 'audio_sha256':meta['audio_sha256'],
                        'feature_sha256':meta['files_sha256']['log_cqt'],
                        'times_sha256':meta['files_sha256']['times_s'], 'frames':len(times)}
        if i % 50 == 0 or i == len(unique):
            print(f'ACOUSTIC {i}/{len(unique)} reused={reused} extracted={generated} elapsed={time.perf_counter()-started:.1f}s',flush=True)
    write_json(dest/'acoustic-index.json', {'features':cfg,'recordings':index,'reused':reused,'extracted':generated})
    for fold, splits in folds.items():
        fold_dir = dest/f'fold{fold}'; fold_dir.mkdir()
        manifest = manifests/f'fold{fold}.jsonl'
        scope = training_scope(splits['train'])
        for split, rows in splits.items():
            for row in rows:
                ident=row['id']; record_path=Path(index[ident]['path'])
                times=np.load(record_path/'times_s.npy', mmap_mode='r', allow_pickle=False)
                folder=fold_dir/split/ident; folder.mkdir(parents=True)
                meta={'id':ident,'split':split,'fold':fold,'manifest_sha256':sha256_file(manifest),
                      'times_sha256':index[ident]['times_sha256'],'versions':{'baseline25':PROJECTION_VERSION,'quality169':PROJECTION_169_VERSION},'files':{}}
                for projection, classes in (('baseline25',CLASSES_25),('quality169',CLASSES_169)):
                    target,valid=create_targets(row,times,projection,classes)
                    if len(target)!=index[ident]['frames'] or np.any(target[~valid]!=-1): raise ValueError('Máscara inválida')
                    for name,arr in [('target_'+projection,target),('valid_'+projection,valid)]:
                        np.save(folder/(name+'.npy'),arr,allow_pickle=False)
                        meta['files'][name]=sha256_file(folder/(name+'.npy'))
                write_json(folder/'metadata.json',meta)
        total=squares=0.; count=0
        for row in splits['train']:
            x=np.load(Path(index[row['id']]['path'])/'log_cqt.npy',mmap_mode='r',allow_pickle=False)
            total+=np.sum(x,dtype=np.float64); squares+=np.sum(np.square(x,dtype=np.float64),dtype=np.float64); count+=x.size
        mean=total/count; std=np.sqrt(max(0.,squares/count-mean**2))
        if not np.isfinite(std) or std < 1e-8: raise ValueError('Normalizador inválido')
        write_json(fold_dir/'normalizer.json',{'mean':float(mean),'std':float(std),'elements':count,
                   'scope':scope,'manifest_sha256':sha256_file(manifest), 'features':cfg})
        write_json(fold_dir/'complete.json',{'fold':fold,'scheme':SCHEME,'manifest_sha256':sha256_file(manifest),
                   'train':len(splits['train']),'val':len(splits['val']), 'normalizer_sha256':sha256_file(fold_dir/'normalizer.json'),
                   'acoustic_index_sha256':sha256_file(dest/'acoustic-index.json'),'projection169_version':PROJECTION_169_VERSION,
                   'target_manifest_sha256':target_manifest_digest(fold_dir)})
        print(f'FOLD {fold} train={len(splits["train"])} val={len(splits["val"])} elapsed={time.perf_counter()-started:.1f}s',flush=True)
    write_json(dest/'complete.json',{'folds':5,'unique_recordings':len(unique),'reused':reused,'extracted':generated,
               'elapsed_s':time.perf_counter()-started,'acoustic_index_sha256':sha256_file(dest/'acoustic-index.json')})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifests',type=Path,required=True);p.add_argument('--legacy-cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    root=Path('experimentos/saidas').resolve()
    if not a.out.resolve().is_relative_to(root) or a.out.resolve()==root: p.error('Destino deve estar em experimentos/saidas')
    run(a.manifests,a.legacy_cache,a.out)


if __name__=='__main__': main()

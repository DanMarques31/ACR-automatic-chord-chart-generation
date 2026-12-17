"""Auditoria controlada de identidade/distribuição, sem seleção de modelos."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from acr.dataset import load_manifest, sha256_file, write_json, ensure_external_output
from acr.labels import structure_label
from acr.partitions import (SCHEME, SPLITS, PARTITION_VERSION, verify_sources, read_ids,
                            reconstruct_published, read_rowe_mapping, identity_relations,
                            derive_records, select_records, training_scope)
from acr.temporal import timeline
from auditoria_independencia import metadata_by_id


def profile(record):
    duration = record['audio_header']['duration']
    labels, qualities, label_events = defaultdict(float), defaultdict(float), Counter()
    for event in record['annotations_original']:
        symbol = event['chord_str']
        weight = max(0., min(duration, event['end_time'])-max(0., event['start_time']))
        labels[symbol] += weight; label_events[symbol] += 1
        parsed = structure_label(symbol)
        quality = symbol if symbol in ('N', 'X') else parsed.get('quality_text_explicit')
        qualities[quality if quality is not None else '(implicit)'] += weight
    segments, _ = timeline(record['annotations_original'], duration, 'baseline25')
    masks, classes, annotated = defaultdict(float), defaultdict(float), []
    for s in segments:
        weight = s['end']-s['start']
        if s['source_indices']: annotated.append(weight)
        if s['valid']: classes[s['target']] += weight
        else: masks[s['reason']] += weight
    return {'duration': duration, 'labels': dict(labels), 'qualities': dict(qualities),
            'label_events': dict(label_events), 'annotated': math.fsum(annotated),
            'classes': dict(classes), 'masks': dict(masks)}


def distribution(records, profiles, rare_labels):
    labels, qualities, classes, masks, events, support = (Counter() for _ in range(6))
    durations, annotated = [], []
    for row in records:
        p = profiles[row['id']]
        durations.append(p['duration']); annotated.append(p['annotated'])
        for target, field in ((labels, 'labels'), (qualities, 'qualities'), (classes, 'classes'),
                              (masks, 'masks'), (events, 'label_events')):
            target.update(p[field])
        support.update(p['labels'].keys())
    total, annotated_s, valid = math.fsum(durations), math.fsum(annotated), math.fsum(classes.values())
    stats = dict(zip(('min', 'p05', 'median', 'p95', 'max'), map(float, np.percentile(durations, [0, 5, 50, 95, 100])))) if durations else None
    return {'recordings': len(records), 'audio_duration_s': total, 'duration_stats_s': stats,
            'annotated_union_s': annotated_s, 'baseline25_valid_union_s': valid,
            'coverage_audio': valid/total if total else None,
            'coverage_annotated': valid/annotated_s if annotated_s else None,
            'distinct_original_labels': len(labels), 'events': sum(events.values()),
            'N': {'events': events['N'], 'clipped_event_duration_s': labels['N']},
            'X': {'events': events['X'], 'clipped_event_duration_s': labels['X']},
            'rare_train_labels': len(rare_labels),
            'rare_train_label_duration_s': sum(labels[label] for label in rare_labels),
            'label_duration_s': dict(labels), 'label_recording_support': dict(support),
            'quality_text_duration_s': dict(qualities), 'baseline25_duration_s': dict(classes),
            'masked_by_reason_s': dict(masks)}


def tv_distance(a, b):
    sa, sb = sum(a.values()), sum(b.values())
    return .5*sum(abs(a.get(k, 0)/sa-b.get(k, 0)/sb) for k in set(a)|set(b)) if sa and sb else None


def audit(manifest, source_root, lock_path, dataset_dir, relation_policy, out):
    out, source_root = Path(out), Path(source_root)
    ensure_external_output(out, dataset_dir)
    if out.exists(): raise ValueError('Destino já existe; não sobrescrever auditoria')
    lock = json.loads(Path(lock_path).read_text(encoding='utf-8'))
    verify_sources(source_root, lock)
    manifest_hash = sha256_file(manifest)
    base = load_manifest(manifest)
    source_hashes = {r['source_manifest']: r['source_manifest_sha256'] for r in base}
    for path, digest in source_hashes.items():
        if sha256_file(path) != digest: raise ValueError('Manifesto original mudou')
    ids = {r['id'] for r in base}
    folds = reconstruct_published(source_root/'ChordFormer')
    if ids != set(read_ids(source_root/'ChordFormer/data/all_1217.csv')):
        raise ValueError('Universo publicado difere do local')
    # Compara bytes das listas/código com o upstream, sem executar nenhum deles.
    upstream_equal = all((source_root/'ChordFormer'/entry['path']).read_bytes() ==
                         (source_root/'ISMIR2019-Large-Vocabulary-Chord-Recognition'/entry['path']).read_bytes()
                         for entry in lock['sources'][0]['files'])
    rowe = source_root/'curriculum-learning-acr'
    mapping = read_rowe_mapping(rowe/'data/filename_mapping.pkl')
    if set(mapping.values()) != ids: raise ValueError('Mapa Rowe não cobre o universo')
    rowe_checks = {}
    for name in ('humphrey_bello_folds', 'stratified_folds'):
        rowe_checks[name] = []
        tests = Counter()
        for i, f in enumerate(folds):
            mapped = {s: {mapping[int(v)] for v in read_ids(rowe/f'data/{name}/{s}{i:02d}.csv')}
                      for s in ('train', 'test')}
            if mapped['train'] & mapped['test'] or mapped['train'] | mapped['test'] != ids:
                raise ValueError('Partição Rowe inválida')
            tests.update(mapped['test'])
            rowe_checks[name].append({'test_matches_chordformer': mapped['test'] == set(f['test']),
                                      'pool_matches_chordformer': mapped['train'] == set(f['train'])|set(f['val']),
                                      'pool': len(mapped['train']), 'test': len(mapped['test'])})
        if set(tests.values()) != {1}: raise ValueError('Rotação Rowe inconsistente')
    metadata = metadata_by_id(Path(dataset_dir)/'references_v2')
    policy = json.loads(Path(relation_policy).read_text(encoding='utf-8'))
    relations = identity_relations({i: metadata.get(i, {}) for i in ids}, policy)
    derived = derive_records(base, folds, relations)
    profiles = {r['id']: profile(r) for r in base}
    local = {s: {r['id'] for r in base if r['original_split'] == s} for s in SPLITS}
    summary = {'version': PARTITION_VERSION, 'partition_scheme': SCHEME,
               'manifest_sha256': manifest_hash, 'source_lock_sha256': sha256_file(lock_path),
               'relation_policy_sha256': sha256_file(relation_policy),
               'sources': [{'repository': s['repository'], 'commit': s['commit']} for s in lock['sources']],
               'upstream_files_identical': upstream_equal, 'rowe': rowe_checks,
               'identity_relations': relations, 'metadata_missing': sum(bool(metadata.get(i, {}).get('error')) or i not in metadata for i in ids),
               'audio_hash_audit': 'Historical notebook 04: 1217 hashes, zero duplicate groups. Not recomputed; current byte identity not revalidated.',
               'annotation_scope': 'Controlled structural distribution audit; no model/vocabulary/feature selection from held-out annotations.',
               'rare_rule': 'Original labels in 1-4 eligible training recordings; unseen reported separately; not a model filter.',
               'folds': [], 'files': {}}
    out.mkdir(parents=True)
    write_json(out/'relations.json', relations)
    for i, f in enumerate(folds):
        train = select_records(derived, fold_id=i, split='train')
        training_scope(train)
        support = Counter(label for r in train for label in profiles[r['id']]['labels'])
        rare = {label for label, count in support.items() if 0 < count < 5}
        entry = {'fold_id': str(i), 'splits': {}, 'local_correspondence': {},
                 'prior_train_exposure_in_test': len(local['train'] & set(f['test']))}
        published_groups, eligible_groups = defaultdict(set), defaultdict(set)
        for row in derived:
            if row['evaluation_context']['fold_id'] != str(i): continue
            split = row['evaluation_context']['split']
            published_groups[row['relation_group']].add(split)
            if row['eligible_primary']: eligible_groups[row['relation_group']].add(split)
        entry['published_cross_split_groups'] = sum(len(v) > 1 for v in published_groups.values())
        entry['eligible_cross_split_groups'] = sum(len(v) > 1 for v in eligible_groups.values())
        if entry['eligible_cross_split_groups']:
            raise ValueError('Grupo conhecido atravessa splits elegíveis')
        for split in SPLITS:
            published = select_records(derived, fold_id=i, split=split, eligible_only=False)
            eligible = select_records(derived, fold_id=i, split=split)
            stats = distribution(eligible, profiles, rare)
            stats['unseen_train_labels'] = len(set(stats['label_duration_s'])-set(support))
            stats['unseen_train_label_duration_s'] = sum(v for k, v in stats['label_duration_s'].items() if k not in support)
            stats['published_recordings'] = len(published)
            stats['quarantined_ids'] = [r['id'] for r in published if r['quarantine']]
            stats['integrity_ineligible'] = sum(not r['integrity_valid'] for r in published)
            entry['splits'][split] = stats
            entry['local_correspondence'][split] = {'same_ids': set(f[split]) == local[split],
                                                     'intersection': len(set(f[split]) & local[split])}
        for split in SPLITS:
            entry['splits'][split]['quality_tvd_vs_train'] = tv_distance(
                entry['splits'][split]['quality_text_duration_s'], entry['splits']['train']['quality_text_duration_s'])
        # Uma gravação ocorre em cada split oficial mesmo quando inelegível.
        path = out/f'fold{i}.jsonl'
        with path.open('x', encoding='utf-8') as stream:
            for r in derived:
                if r['evaluation_context']['fold_id'] == str(i):
                    stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n')
        summary['files'][path.name] = sha256_file(path)
        summary['folds'].append(entry)
    if sha256_file(manifest) != manifest_hash: raise ValueError('Manifesto-base mudou durante auditoria')
    for path, digest in source_hashes.items():
        if sha256_file(path) != digest: raise ValueError('Original mudou durante auditoria')
    summary['code_sha256'] = {p.name: sha256_file(p) for p in [Path(__file__), Path('src/acr/partitions.py')]}
    write_json(out/'audit.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('experimentos/saidas/pipeline-chords1217/manifest/manifest.jsonl'))
    parser.add_argument('--sources', type=Path, default=Path('experimentos/saidas/folds-chords1217/fontes'))
    parser.add_argument('--lock', type=Path, default=Path('configs/fontes-folds-chords1217.json'))
    parser.add_argument('--dataset-dir', type=Path, default=Path('datasets/chords1217'))
    parser.add_argument('--relations', type=Path, default=Path('configs/quarentena-chords1217.json'))
    parser.add_argument('--out', type=Path, default=Path('experimentos/saidas/folds-chords1217/auditoria-v1'))
    args = parser.parse_args()
    report = audit(args.manifest, args.sources, args.lock, args.dataset_dir, args.relations, args.out)
    for fold in report['folds']:
        print('Fold', fold['fold_id'], {s: (v['published_recordings'], v['recordings']) for s, v in fold['splits'].items()})


if __name__ == '__main__': main()

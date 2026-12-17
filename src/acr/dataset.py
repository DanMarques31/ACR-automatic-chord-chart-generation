"""Leitura de originais, cabeçalhos e manifesto derivado sem copiar fonogramas."""
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath

import soundfile as sf

from . import SCHEMA_VERSION
from .labels import structure_label, PROJECTION_VERSION
from .temporal import timeline, covered_seconds


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False)+'\n', encoding='utf-8')


def ensure_external_output(output, dataset_dir):
    if Path(output).resolve().is_relative_to(Path(dataset_dir).resolve()):
        raise ValueError('Saída não pode ficar dentro dos dados originais')


def load_manifest(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def apply_quarantine(records, policy):
    """Cenário principal exclui itens de treino; divisões de origem não mudam."""
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('IDs duplicados entre/dentro de partições')
    seen = set()
    for case in policy['cases']:
        a, b = case['train_id'], case['counterpart_id']
        if a in seen: raise ValueError('Caso de quarentena duplicado')
        seen.add(a)
        if a not in by_id or b not in by_id:
            raise ValueError('Par da auditoria ausente: ' + a + ' / ' + b)
        if by_id[a]['original_split'] != 'train' or by_id[b]['original_split'] != case['counterpart_split']:
            raise ValueError('Partição incompatível com a auditoria: ' + a)
        for ident, other in ((a, b), (b, a)):
            by_id[ident].setdefault('audit_relations', []).append({
                'other_id': other, 'classification': case['classification'],
                'source': policy['source']})
        by_id[a]['quarantine'] = {'policy_version': policy['version'], **case}
        by_id[a]['eligible_primary'] = False
        by_id[a]['eligibility_reasons'].append('quarantine_related_recording')
    return records


def coverage(records):
    total_duration = sum(r['audio_header']['duration'] for r in records if r['audio_header'])
    valid = [r for r in records if r['audio_header']]
    original_time, projected_time, raw_time, events, representable = 0., 0., 0., 0, 0
    representable_time, positive_events = 0., 0
    from .labels import map_label
    for row in valid:
        d, labels = row['audio_header']['duration'], row['annotations_original']
        original_time += covered_seconds(timeline(labels, d, 'original')[0])
        projected_time += covered_seconds(timeline(labels, d, 'baseline25')[0])
        raw_time += sum(max(0., float(e['end_time'])-float(e['start_time'])) for e in labels)
        events += len(labels)
        representable += sum(map_label(e['chord_str'])[0] is not None for e in labels)
        for event in labels:
            if map_label(event['chord_str'])[0] is not None:
                delta = max(0., float(event['end_time'])-float(event['start_time']))
                representable_time += delta
                positive_events += delta > 0
    return {'recordings': len(records), 'audio_duration_s': total_duration,
            'events': events, 'raw_annotated_event_duration_s': raw_time,
            'original_valid_union_s': original_time, 'baseline25_valid_union_s': projected_time,
            'baseline25_audio_coverage': projected_time/total_duration if total_duration else None,
            'baseline25_representable_events': representable,
            'baseline25_representable_positive_events': positive_events,
            'baseline25_representable_raw_event_duration_s': representable_time,
            'baseline25_raw_event_duration_coverage': representable_time/raw_time if raw_time else None,
            'baseline25_event_coverage': representable/events if events else None}


def build_manifest(dataset_dir, output, quarantine_path):
    dataset_dir, output = Path(dataset_dir).resolve(), Path(output)
    ensure_external_output(output, dataset_dir)
    policy = json.loads(Path(quarantine_path).read_text(encoding='utf-8'))
    records, sources, lexicon = [], {}, {}
    for split in ('train', 'val', 'test'):
        source = dataset_dir / f'Chords1217.{split}.jsonl'
        source_hash = sha256_file(source)
        sources[split] = {'path': str(source), 'sha256': source_hash}
        for index, original in enumerate(load_manifest(source)):
            filename = PurePosixPath(original['audio_path'].replace('\\', '/')).name
            if not filename.lower().endswith('.flac'): raise ValueError('Formato inesperado')
            ident, audio_path = Path(filename).stem, dataset_dir / 'audio' / filename
            reasons, header = [], None
            try:
                info = sf.info(audio_path)
                header = {'duration': info.duration, 'sample_rate': info.samplerate,
                          'samples': info.frames, 'channels': info.channels,
                          'format': info.format, 'subtype': info.subtype}
                if (abs(info.duration - float(original['duration'])) > 1e-6 or
                    info.samplerate != original['sample_rate'] or info.frames != original['num_samples'] or
                    info.channels != original['channels'] or info.format != 'FLAC'):
                    reasons.append('header_metadata_mismatch')
            except (OSError, RuntimeError, ValueError) as exc:
                reasons.append('unreadable_audio: '+str(exc))
            events = original['label']
            for event in events:
                symbol = event['chord_str']
                lexicon[symbol] = structure_label(symbol)
            issues = []
            if header:
                _, issues = timeline(events, header['duration'])
            if not events: reasons.append('no_annotations')
            if any(x['reason'] in ('invalid_time', 'nonfinite_time') for x in issues):
                reasons.append('invalid_annotation_times')
            if any(x['reason'] == 'nonpositive_duration' and x['duration_s'] < 0 for x in issues):
                reasons.append('negative_annotation_duration')
            record = {'schema_version': SCHEMA_VERSION, 'id': ident, 'original_split': split,
                      'audio_path': str(audio_path), 'source_manifest': str(source),
                      'source_manifest_sha256': source_hash, 'source_row_index': index,
                      'original_metadata': {k: v for k, v in original.items() if k != 'label'},
                      'annotations_original': events, 'audio_header': header,
                      'annotation_external_paths': {
                          'lab': str(dataset_dir/'chordlab'/(ident+'.lab')),
                          'jams': str(dataset_dir/'references_v2'/(ident+'.jams'))},
                      'temporal_issues': issues, 'integrity_valid': not reasons,
                      'eligible_primary': not reasons, 'eligibility_reasons': reasons,
                      'quarantine': None}
            records.append(record)
    apply_quarantine(records, policy)
    verified_cases = []
    by_id = {r['id']: r for r in records}
    for case in policy['cases']:
        entry = dict(case)
        entry['files_verified'] = all(by_id[case[k]]['integrity_valid'] for k in ('train_id', 'counterpart_id'))
        entry['metadata_from_jams'] = {}
        for key in ('train_id', 'counterpart_id'):
            path = dataset_dir/'references_v2'/(case[key]+'.jams')
            try:
                meta = json.loads(path.read_text(encoding='utf-8'))['file_metadata']
                entry['metadata_from_jams'][key] = {k: meta.get(k) for k in ('artist', 'title')}
            except (OSError, ValueError, KeyError):
                entry['metadata_from_jams'][key] = None
        verified_cases.append(entry)
    train = [r for r in records if r['original_split'] == 'train']
    summary = {'schema_version': SCHEMA_VERSION, 'projection_version': PROJECTION_VERSION,
               'sources': sources, 'quarantine_policy_sha256': sha256_file(quarantine_path),
               'quarantine_verified_cases': verified_cases,
               'original_splits': dict(Counter(r['original_split'] for r in records)),
               'eligible_primary_splits': dict(Counter(r['original_split'] for r in records if r['eligible_primary'])),
               'integrity_failed': sum(not r['integrity_valid'] for r in records),
               'quarantined': sum(r['quarantine'] is not None for r in records),
               'coverage_train_original_split': coverage(train),
               'coverage_train_primary': coverage([r for r in train if r['eligible_primary']]),
               'audio_hash_scope': 'headers only for full corpus; full SHA-256 for pilot files',
               'independence_status': 'not established; four known training cases quarantined'}
    for split, source in sources.items():
        if sha256_file(source['path']) != source['sha256']:
            raise ValueError('Manifesto original mudou durante a leitura: '+split)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'manifest.jsonl'
    with path.open('w', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    summary['derived_manifest_sha256'] = sha256_file(path)
    write_json(output/'labels_structured.json', lexicon)
    write_json(output/'manifest_summary.json', summary)
    return summary

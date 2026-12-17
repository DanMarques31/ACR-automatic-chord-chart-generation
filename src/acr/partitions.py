"""Partições publicadas e elegibilidade derivada; não lê features ou áudio."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from itertools import combinations
import json
from pathlib import Path
import pickletools

import numpy as np

from .dataset import sha256_file

SPLITS = ('train', 'val', 'test')
SCHEME = 'chordformer-77bec513-guarded-v1'
PARTITION_VERSION = 'published-folds-v1'


def verify_sources(root, lock):
    """Confere todos os arquivos pequenos contra o lock público versionado."""
    for source in lock['sources']:
        for entry in source['files']:
            path = Path(root)/source['directory']/entry['path']
            if sha256_file(path) != entry['sha256']:
                raise ValueError('Fonte divergiu do lock: ' + str(path))


def read_ids(path):
    ids = Path(path).read_text(encoding='utf-8').splitlines()
    if not ids or any(not i or i != i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Lista de IDs vazia, repetida ou inválida: '+str(path))
    return ids


def reconstruct_published(source_dir):
    """Reproduz o RNG legado sequencial dos autores, sem executar código remoto.

    trainXX.csv contém 80%, não o treino final. A permutação NÃO reinicia por
    fold: a mesma instância RandomState(20190326) avança nos cinco arquivos.
    """
    source_dir = Path(source_dir)
    universe = set(read_ids(source_dir/'data/all_1217.csv'))
    rng = np.random.RandomState(20190326)
    folds = []
    for fold in range(5):
        pool = read_ids(source_dir/f'data/train{fold:02d}.csv')
        test = read_ids(source_dir/f'data/test{fold:02d}.csv')
        n = len(pool)//4
        if n == 0:
            raise ValueError('Pool insuficiente para validação')
        shuffled = [pool[i] for i in rng.permutation(len(pool))]
        folds.append({'train': shuffled[:-n], 'val': shuffled[-n:], 'test': test})
    validate_folds(folds, universe)
    return folds


def validate_folds(folds, universe):
    if len(folds) != 5:
        raise ValueError('São necessários cinco folds')
    tested = Counter()
    for fold in folds:
        if set(fold) != set(SPLITS):
            raise ValueError('Splits incompletos')
        for split in SPLITS:
            if not fold[split] or len(set(fold[split])) != len(fold[split]):
                raise ValueError('IDs vazios/repetidos dentro do split')
        sets = [set(fold[s]) for s in SPLITS]
        if any(a & b for a, b in combinations(sets, 2)) or set.union(*sets) != set(universe):
            raise ValueError('Exclusividade/cobertura violada')
        tested.update(fold['test'])
    if set(tested) != set(universe) or set(tested.values()) != {1}:
        raise ValueError('Cada gravação deve ser teste exatamente uma vez')


def read_rowe_mapping(path):
    """Extrai pares string/int por opcodes; não desserializa/executa pickle."""
    allowed = {'PROTO', 'EMPTY_DICT', 'BINPUT', 'LONG_BINPUT', 'MARK',
               'BINUNICODE', 'BININT', 'BININT1', 'BININT2', 'SETITEMS', 'STOP'}
    tokens = []
    for op, arg, _ in pickletools.genops(Path(path).read_bytes()):
        if op.name not in allowed:
            raise ValueError('Opcode inesperado no mapeamento de IDs')
        if op.name in ('BINUNICODE', 'BININT', 'BININT1', 'BININT2'):
            tokens.append(arg)
    if len(tokens) % 2:
        raise ValueError('Mapa incompleto')
    mapping = {}
    for name, index in zip(tokens[::2], tokens[1::2]):
        if not isinstance(name, str) or not isinstance(index, int) or index in mapping:
            raise ValueError('Mapa público inválido')
        mapping[index] = name
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('Nomes repetidos no mapa')
    return mapping


def identity_relations(metadata, known_policy):
    """Relações suspeitas; igualdade textual/obra não confirma mesma gravação."""
    links = defaultdict(set)
    for case in known_policy['cases']:
        pair = tuple(sorted((case['train_id'], case['counterpart_id'])))
        links[pair].add('audited:'+case['classification'])
    for fields in (('song_id',), ('artist', 'title')):
        groups = defaultdict(list)
        for ident, values in metadata.items():
            key = tuple(str(values.get(f) or '').strip().casefold() for f in fields)
            if all(key):
                groups[key].append(ident)
        for group in groups.values():
            for a, b in combinations(sorted(group), 2):
                links[(a, b)].add('metadata_exact:'+'+'.join(fields))
    return [{'ids': list(pair), 'evidence': sorted(evidence)} for pair, evidence in sorted(links.items())]


def relation_groups(universe, relations):
    parent = {i: i for i in universe}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for relation in relations:
        a, b = relation['ids']
        if a not in parent or b not in parent:
            raise ValueError('Relação contém ID fora do universo')
        x, y = find(a), find(b)
        parent[max(x, y)] = min(x, y)
    return {i: find(i) for i in sorted(universe)}


def derive_records(base_records, folds, relations, scheme=SCHEME):
    """Preserva memberships; exclui partições de menor prioridade por grupo.

    Prioridade test > val > train. Também protege val/test, sem deslocar IDs
    entre splits. A quarentena antiga é descartada e recalculada por fold.
    """
    by_id = {r['id']: r for r in base_records}
    if len(by_id) != len(base_records):
        raise ValueError('IDs duplicados no manifesto-base')
    validate_folds(folds, set(by_id))
    groups = relation_groups(by_id, relations)
    derived = []
    for fold_id, fold in enumerate(folds):
        assignments = {ident: split for split in SPLITS for ident in fold[split]}
        group_splits = defaultdict(set)
        for ident, split in assignments.items():
            group_splits[groups[ident]].add(split)
        keep = {g: max(splits, key=SPLITS.index) for g, splits in group_splits.items()}
        for ident in sorted(by_id):
            row = deepcopy(by_id[ident])
            split, group = assignments[ident], groups[ident]
            row['evaluation_context'] = {'partition_scheme': scheme, 'fold_id': str(fold_id), 'split': split}
            row['published_membership'] = split
            row['relation_group'] = group
            row['quarantine'] = None
            row['eligibility_reasons'] = [r for r in row['eligibility_reasons']
                                          if r != 'quarantine_related_recording']
            row['eligible_primary'] = row['integrity_valid'] and not row['eligibility_reasons']
            if split != keep[group]:
                row['quarantine'] = {'policy_version': PARTITION_VERSION,
                                     'reason': 'cross_split_relation_group', 'group': group,
                                     'retained_split': keep[group], 'fold_id': str(fold_id)}
                row['eligible_primary'] = False
                row['eligibility_reasons'].append('quarantine_cross_split_group')
            derived.append(row)
    return derived


def select_records(records, *, fold_id, split, scheme=None, eligible_only=True):
    if split not in SPLITS or str(fold_id) not in {str(i) for i in range(5)}:
        raise ValueError('Selecionar explicitamente fold 0–4 e split train/val/test')
    selected = [r for r in records if r.get('evaluation_context', {}).get('fold_id') == str(fold_id)
                and r['evaluation_context']['split'] == split
                and (scheme is None or r['evaluation_context']['partition_scheme'] == scheme)]
    if not selected:
        raise ValueError('Seleção não encontrada')
    if len({r['evaluation_context']['partition_scheme'] for r in selected}) != 1:
        raise ValueError('Esquemas misturados; informe scheme')
    if len({r['id'] for r in selected}) != len(selected):
        raise ValueError('IDs repetidos na seleção')
    return sorted([r for r in selected if not eligible_only or r['eligible_primary']], key=lambda r: r['id'])


def training_scope(records):
    """Guard de entrada/proveniência para futuros ajustes; nenhum fit realizado."""
    if not records or any(not r['eligible_primary'] or r['evaluation_context']['split'] != 'train'
                          for r in records):
        raise ValueError('Ajustes requerem somente treino elegível')
    context = records[0]['evaluation_context']
    if any(r['evaluation_context'] != context for r in records) or len({r['id'] for r in records}) != len(records):
        raise ValueError('Contextos ou IDs incompatíveis')
    digest = hashlib.sha256(json.dumps(sorted((r['id'], r['source_manifest_sha256']) for r in records),
                                       separators=(',', ':')).encode()).hexdigest()
    return {'evaluation_context': dict(context), 'recordings': len(records), 'training_membership_sha256': digest}

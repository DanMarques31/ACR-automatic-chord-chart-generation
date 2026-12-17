"""Dados supervisionados baseline25, com isolamento por gravação/contexto."""
import json


from .partitions import training_scope


def load_development_records(path, scheme, fold_id):
    """Lê memberships para filtrar; referências de teste não são usadas."""
    splits = {'train': [], 'val': []}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            context = row.get('evaluation_context', {})
            if context.get('partition_scheme') != scheme or context.get('fold_id') != str(fold_id):
                raise ValueError('Manifesto contém contexto inesperado')
            split = context.get('split')
            if split in splits and row['eligible_primary']:
                if row['quarantine'] is not None or not row['integrity_valid']:
                    raise ValueError('Elegibilidade contraditória')
                splits[split].append(row)
    validate_development(splits['train'], splits['val'], scheme, fold_id)
    return splits


def validate_development(train, validation, scheme, fold_id):
    training_scope(train)
    for split, rows in (('train', train), ('val', validation)):
        if not rows or len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Seleção vazia ou com IDs repetidos')
        for row in rows:
            if row['evaluation_context'] != {'partition_scheme': scheme, 'fold_id': str(fold_id), 'split': split}:
                raise ValueError('Gravação fora da partição de desenvolvimento')
            if not row['eligible_primary'] or row['quarantine'] is not None or not row['integrity_valid']:
                raise ValueError('Gravação inelegível')
    if {r['id'] for r in train} & {r['id'] for r in validation}:
        raise ValueError('Gravação compartilhada entre treino e validação')
    if {r['relation_group'] for r in train} & {r['relation_group'] for r in validation}:
        raise ValueError('Grupo conhecido compartilhado entre treino e validação')

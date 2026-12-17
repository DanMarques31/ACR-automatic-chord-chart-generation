"""Avaliação complementar pós-defesa; usa somente durações de treino na seleção."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pandas as pd

from avaliacao_definitiva import manifest_rows, score_record
from acr.evaluation import aggregate_cross_validation
from acr.temporal import timeline


def select_majority(table, fold, projection):
    train = table[(table.fold == fold) & (table.particao == 'train') & (table.projecao == projection)]
    if train.empty or train.classe.duplicated().any() or (train.duracao_elegivel_s < 0).any():
        raise ValueError('Distribuição de treinamento inválida')
    train = train.sort_values(['duracao_elegivel_s', 'classe'], ascending=[False, True])
    return str(train.iloc[0].classe), float(train.iloc[0].duracao_elegivel_s), float(train.duracao_elegivel_s.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifests',type=Path,required=True)
    args = parser.parse_args()
    root = Path('experimentos/saidas')
    out = args.output.resolve()
    if not out.is_relative_to(root.resolve()) or out.exists():
        raise ValueError('Use um diretório novo em experimentos/saidas')
    manifests=args.manifests
    durations=defaultdict(float)
    for fold in range(5):
        for row in manifest_rows(manifests/f'fold{fold}.jsonl',fold,'train'):
            for projection in ('baseline25','quality169'):
                segments,_=timeline(row['annotations_original'],row['audio_header']['duration'],projection)
                for seg in segments:
                    if seg['valid']:durations[(fold,projection,seg['target'])]+=seg['end']-seg['start']
    table=pd.DataFrame([dict(fold=f,particao='train',projecao=p,classe=c,duracao_elegivel_s=d) for (f,p,c),d in durations.items()])
    output = {}
    for model, projection in [('majority25','baseline25'),('majority169','quality169')]:
        all_reports = {'own': [], 'common25': []}
        quality = {key: defaultdict(lambda:[0.,0.]) for key in all_reports}
        selected = []
        for fold in range(5):
            label, duration, total = select_majority(table, fold, projection)
            selected.append({'fold':fold,'classe':label,'duracao_s':duration,'proporcao':duration/total})
            rows = manifest_rows(manifests/f'fold{fold}.jsonl', fold, 'test')
            for row in rows:
                prediction=[{'start_time':0.,'end_time':row['audio_header']['duration'],'chord_str':label}]
                scores=score_record(row,prediction,projection)
                for domain,data in scores.items():
                    m=data['metrics']; all_reports[domain].append(m)
                    for q,values in data['quality_s'].items():
                        quality[domain][q][0]+=values[0]; quality[domain][q][1]+=values[1]
                    matching=sum(v for k,v in data['confusion_s'].items() if k.split('|')[0]==k.split('|')[1])
                    if abs(matching-m['correct_duration_s'])>1e-6: raise ValueError('Contagem independente divergente')
        result={'selection':selected,'domains':{}}
        for domain,reports in all_reports.items():
            agg=aggregate_cross_validation(reports)
            result['domains'][domain]={'aggregate':agg,'quality':{q:{'support_s':v[0],'correct_s':v[1],
                  'recall':v[1]/v[0] if v[0] else None} for q,v in quality[domain].items()}}
        output[model]=result
    out.mkdir(parents=True)
    (out/'resultados.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__': main()

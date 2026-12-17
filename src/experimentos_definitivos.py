"""Fila explícita por modelo/fold; não inicia execução sem comando run."""
import argparse
import atexit
import json
import os
from pathlib import Path
import sys
import time

from acr.definitive import read_json, run_config, train_one, verify_preparation, write_json
from acr.dataset import sha256_file

ORDER=('cnn25','cnn169','btc25','btc169')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('preflight','run','status','stop'))
    p.add_argument('--config',type=Path,required=True);p.add_argument('--prep',type=Path,required=True)
    p.add_argument('--manifests',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+',choices=ORDER,default=list(ORDER))
    p.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    a=p.parse_args();root=Path(os.environ.get('ACR_SAIDAS_ROOT','experimentos/saidas')).resolve();out=a.out.resolve()
    if not out.is_relative_to(root) or out==root:p.error('Saída deve estar em experimentos/saidas')
    if a.action=='status':
        state=read_json(out/'queue.json') if (out/'queue.json').exists() else {'status':'não iniciada','jobs':[],'runs':{}}
        for model,fold in state.get('jobs',[]):
            key=f'{model}/fold{fold}';folder=out/model/f'fold{fold}'
            item=state['runs'].setdefault(key,{'status':'pending'})
            history=folder/'history.json'
            if history.exists():
                rows=read_json(history)
                if rows:item['last_epoch']=rows[-1]['epoch'];item['epoch_seconds']=sum(r['elapsed_s'] for r in rows)
            item['directory']=str(folder)
        print(json.dumps(state,ensure_ascii=False,indent=2));return
    if a.action=='stop':
        if not (out/'queue.lock').exists(): raise ValueError('Não há fila ativa identificada pela trava')
        (out/'STOP').write_text('parar ao final da época\n',encoding='utf8')
        print('Parada solicitada: aguarde a conclusão da época e o checkpoint.');return
    config=read_json(a.config)
    jobs=[(model,fold) for model in ORDER if model in a.models for fold in range(5) if fold in a.folds]
    for fold in sorted(set(f for _,f in jobs)):
        verify_preparation(a.manifests,a.prep,fold)
    for model,fold in jobs:
        if model not in config: raise ValueError('Configuração ausente: '+model)
        run_config(config[model],model,fold,a.prep,a.manifests)
    if a.action=='preflight':
        if (out/'queue.lock').exists(): raise ValueError('Fila com trava ativa ou órfã; inspecione o processo antes de prosseguir')
        queue_path=out/'queue.json'
        if queue_path.exists():
            state=read_json(queue_path)
            if state['config_sha256']!=sha256_file(a.config) or state['jobs']!=[[m,f] for m,f in jobs]:
                raise ValueError('Fila existente incompatível')
        for model,fold in jobs:
            folder=out/model/f'fold{fold}'
            if folder.exists():
                expected=run_config(config[model],model,fold,a.prep,a.manifests)
                if not (folder/'config.json').exists() or read_json(folder/'config.json')!=expected:
                    raise ValueError('Configuração de execução existente incompatível: '+str(folder))
                if (folder/'completed.json').exists():
                    summary=read_json(folder/'completed.json')
                    if summary['config_sha256']!=sha256_file(folder/'config.json') or summary['best_sha256']!=sha256_file(folder/'best.pt'):
                        raise ValueError('Checkpoint concluído incompatível: '+str(folder))
                elif not (folder/'last.pt').exists():
                    raise ValueError('Execução incompleta sem last.pt: '+str(folder))
        print(f'Preflight válido: {len(jobs)} execuções; nenhuma iniciada.');return
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'queue.lock'
    with lock.open('x',encoding='utf8') as f: f.write(str(os.getpid()))
    atexit.register(lambda: lock.unlink(missing_ok=True))
    (out/'STOP').unlink(missing_ok=True)
    queue_path=out/'queue.json'; settings_hash=sha256_file(a.config)
    if queue_path.exists():
        state=read_json(queue_path)
        if state['config_sha256']!=settings_hash or state['jobs']!=[[m,f] for m,f in jobs]:
            raise ValueError('Fila incompatível com configuração ou seleção anterior')
    else:
        state={'config_sha256':settings_hash,'jobs':[[m,f] for m,f in jobs], 'runs':{},'status':'running',
               'elapsed_recorded_s':0.}
    started=time.perf_counter()
    for model,fold in jobs:
        key=f'{model}/fold{fold}';folder=out/model/f'fold{fold}'
        if (folder/'completed.json').exists():
            summary=read_json(folder/'completed.json')
            if (read_json(folder/'config.json')!=run_config(config[model],model,fold,a.prep,a.manifests)
                or summary['config_sha256']!=sha256_file(folder/'config.json')
                or summary['best_sha256']!=sha256_file(folder/'best.pt')):
                raise ValueError('Resultado concluído incompatível: '+key)
            state['runs'][key]={'status':'completed','summary':summary}
            write_json(queue_path,state);continue
        if folder.exists() and not (folder/'last.pt').exists():
            raise ValueError('Saída incompleta sem last.pt; inspecione antes de retomar: '+str(folder))
        state['runs'][key]={'status':'running'};state['status']='running';write_json(queue_path,state)
        done=sum(v.get('status')=='completed' for v in state['runs'].values())
        print(f'INICIANDO {key} | concluídos={done}/{len(jobs)} | acumulado={state["elapsed_recorded_s"]:.1f}s',flush=True)
        tic=time.perf_counter()
        try:
            completed=train_one(config[model],model,fold,a.prep,a.manifests,folder,resume=folder.exists(),stop_file=out/'STOP')
        except Exception as exc:
            state['runs'][key]={'status':'failed','error':str(exc),'elapsed_s':time.perf_counter()-tic}
            state['elapsed_recorded_s']+=state['runs'][key]['elapsed_s']
            state['status']='failed';write_json(queue_path,state);raise
        if completed is False:
            elapsed=time.perf_counter()-tic;state['elapsed_recorded_s']+=elapsed
            state['runs'][key]={'status':'paused','elapsed_s':elapsed};state['status']='paused'
            write_json(queue_path,state);print(f'PAUSADO {key}; checkpoint salvo.',flush=True);return
        state['runs'][key]={'status':'completed','elapsed_s':time.perf_counter()-tic,'summary':read_json(folder/'completed.json')}
        state['elapsed_recorded_s']+=state['runs'][key]['elapsed_s']
        state['completed_epoch_seconds']=sum(v.get('summary',{}).get('sum_epoch_s',0.) for v in state['runs'].values())
        state['elapsed_current_process_s']=time.perf_counter()-started;write_json(queue_path,state)
    state['status']='completed';write_json(queue_path,state)


if __name__=='__main__':main()

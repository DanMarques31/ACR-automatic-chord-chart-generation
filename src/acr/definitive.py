"""Infraestrutura de treino por fold; só consome treino/validação elegíveis."""
from collections import OrderedDict
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import platform
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .btc import BTC, BTCConfig
from .cnn25 import CNNConfig, TemporalCNN25, masked_cross_entropy
from .dataset import sha256_file
from .features import LogCQTConfig
from .labels import CLASSES_25, CLASSES_169, PROJECTION_VERSION, PROJECTION_169_VERSION
from .logcqt_experiment import SCHEME, validation
from .supervised_data import load_development_records
from .partitions import training_scope


def read_json(path): return json.loads(Path(path).read_text(encoding='utf8'))


def write_json(path, value):
    path = Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,path)


def atomic_save(obj, path):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp);os.replace(tmp,path)


def verify_preparation(manifests, prep, fold):
    manifests, prep = Path(manifests), Path(prep)
    if fold not in range(5): raise ValueError('Fold deve estar entre 0 e 4')
    if not (prep/'complete.json').exists(): raise ValueError('Preparação incompleta')
    manifest=manifests/f'fold{fold}.jsonl'; records=load_development_records(manifest,SCHEME,fold)
    complete=read_json(prep/f'fold{fold}'/'complete.json'); index=read_json(prep/'acoustic-index.json')
    from preparar_experimentos_definitivos import target_manifest_digest
    if (complete['fold']!=fold or complete['scheme']!=SCHEME or complete['manifest_sha256']!=sha256_file(manifest)
        or complete['acoustic_index_sha256']!=sha256_file(prep/'acoustic-index.json')
        or complete['normalizer_sha256']!=sha256_file(prep/f'fold{fold}'/'normalizer.json')
        or complete['projection169_version']!=PROJECTION_169_VERSION or index['features']!=asdict(LogCQTConfig())
        or complete.get('target_manifest_sha256')!=target_manifest_digest(prep/f'fold{fold}')):
        raise ValueError('Preparação incompatível com manifesto/configuração')
    for split, rows in records.items():
        if len(rows)!=complete[split]: raise ValueError('Contagem divergente')
        for row in rows:
            ident=row['id']; info=index['recordings'][ident]; acoustic=Path(info['path'])
            folder=prep/f'fold{fold}'/split/ident; meta=read_json(folder/'metadata.json')
            if (meta['id']!=ident or meta['fold']!=fold or meta['split']!=split
                or meta['manifest_sha256']!=complete['manifest_sha256'] or meta['times_sha256']!=info['times_sha256']
                or meta['versions']!={'baseline25':PROJECTION_VERSION,'quality169':PROJECTION_169_VERSION}):
                raise ValueError('Metadados de alvo divergentes')
            for name,key in [('log_cqt','feature_sha256'),('times_s','times_sha256')]:
                if sha256_file(acoustic/(name+'.npy')) != info[key]: raise ValueError('Feature divergente')
            for name,digest in meta['files'].items():
                if sha256_file(folder/(name+'.npy'))!=digest: raise ValueError('Alvo divergente')
    norm=read_json(prep/f'fold{fold}'/'normalizer.json')
    if norm['scope'] != training_scope(records['train']):
        raise ValueError('Normalizador não pertence ao treino do fold')
    return records,index['recordings'],norm,complete


class FoldWindows(Dataset):
    def __init__(self, rows, index, prep, fold, split, projection, norm, core, context):
        self.index=index;self.prep=Path(prep);self.fold=fold;self.split=split;self.projection=projection
        self.mean=norm['mean'];self.std=norm['std'];self.core=core;self.context=context
        self.rows=[(r['id'],start) for r in rows for start in range(0,index[r['id']]['frames'],core)]
        self.open=OrderedDict()

    def __len__(self): return len(self.rows)
    def close(self):
        for entry in self.open.values():
            for array in entry.values():
                if getattr(array,'_mmap',None) is not None: array._mmap.close()
        self.open.clear()

    def get(self, ident):
        if ident not in self.open:
            a=Path(self.index[ident]['path']); t=self.prep/f'fold{self.fold}'/self.split/ident
            entry={name:np.load((a if name in ('log_cqt','times_s') else t)/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                   for name in ('log_cqt','times_s','target_'+self.projection,'valid_'+self.projection)}
            self.open[ident]=entry
            if len(self.open)>2:
                _, old=self.open.popitem(last=False)
                for arr in old.values():
                    if getattr(arr,'_mmap',None) is not None: arr._mmap.close()
        self.open.move_to_end(ident)
        return self.open[ident]

    def __getitem__(self, index):
        ident,start=self.rows[index]; data=self.get(ident); x=data['log_cqt']
        length=self.core+2*self.context; inputs=np.zeros((144,length),dtype=np.float32)
        left,right=max(0,start-self.context),min(x.shape[1],start+self.core+self.context)
        offset=left-(start-self.context);inputs[:,offset:offset+right-left]=(x[:,left:right]-self.mean)/self.std
        target=np.full(length,-1,dtype=np.int64);mask=np.zeros(length,dtype=bool);end=min(start+self.core,x.shape[1])
        target[self.context:self.context+end-start]=data['target_'+self.projection][start:end]
        mask[self.context:self.context+end-start]=data['valid_'+self.projection][start:end]
        return torch.from_numpy(inputs),torch.from_numpy(target),torch.from_numpy(mask)


def run_config(config, model_name, fold, prep, manifests):
    required=('seed','device','epochs','batch_size','learning_rate','weight_decay','adam_betas','adam_eps','core_frames','context_frames','torch_num_threads')
    if model_name not in ('cnn25','cnn169','btc25','btc169') or fold not in range(5): raise ValueError('Modelo/fold inválido')
    if any(k not in config or config[k] is None for k in required): raise ValueError('Hiperparâmetros devem ser fornecidos explicitamente')
    if any(not isinstance(config[k], int) or isinstance(config[k], bool) for k in ('seed','epochs','batch_size','core_frames','context_frames','torch_num_threads')):
        raise ValueError('Tamanhos, épocas e semente devem ser inteiros')
    if any(not isinstance(config[k], (int,float)) or not math.isfinite(config[k]) for k in ('learning_rate','weight_decay','adam_eps')):
        raise ValueError('Parâmetros numéricos não finitos')
    if not isinstance(config['adam_betas'], (list,tuple)):
        raise ValueError('Adam betas deve ser uma lista de dois valores')
    if config['seed'] != 17: raise ValueError('Esta configuração definitiva exige seed 17')
    if config['core_frames'] != 108: raise ValueError('A validação atual requer núcleo de 108 frames')
    if config['context_frames'] != 6: raise ValueError('Contexto deve corresponder ao modelo atual')
    if (min(config['epochs'],config['batch_size'],config['core_frames'],config['torch_num_threads'])<=0 or config['learning_rate']<=0 or config['weight_decay']<0
        or config['adam_eps']<=0 or len(config['adam_betas'])!=2 or any(not 0<=v<1 for v in config['adam_betas'])):
        raise ValueError('Hiperparâmetros inválidos')
    if config['device'] not in ('cpu','cuda'): raise ValueError('Dispositivo deve ser cpu ou cuda')
    if config['device']=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA indisponível')
    classes=CLASSES_25 if model_name.endswith('25') else CLASSES_169
    result = {'model_name':model_name,'fold':fold,'scheme':SCHEME,'parameters':{k:config[k] for k in required},
            'projection':'baseline25' if len(classes)==25 else 'quality169',
            'projection_version':PROJECTION_VERSION if len(classes)==25 else PROJECTION_169_VERSION,
            'classes':list(classes),'features':asdict(LogCQTConfig()),
            'architecture':asdict(CNNConfig() if model_name.startswith('cnn') else BTCConfig()),
            'parameter_count':{'cnn25':44473,'cnn169':49225,'btc25':2918809,'btc169':2937385}[model_name],
            'optimizer':'AdamW','loss':'cross_entropy_masked_mean','checkpoint_selection':'validation_wcsr_micro_max_first',
            'manifest_sha256':sha256_file(Path(manifests)/f'fold{fold}.jsonl'),
            'preparation_sha256':sha256_file(Path(prep)/'complete.json'),
            'fold_preparation_sha256':sha256_file(Path(prep)/f'fold{fold}'/'complete.json'),
            'normalizer_sha256':sha256_file(Path(prep)/f'fold{fold}'/'normalizer.json'),
            'acoustic_index_sha256':sha256_file(Path(prep)/'acoustic-index.json'),
            'code_sha256':{str(p):sha256_file(p) for p in sorted(Path('src/acr').glob('*.py'))},
            'executor_sha256':sha256_file(Path('src/experimentos_definitivos.py')),
            'preparation_script_sha256':sha256_file(Path('src/preparar_experimentos_definitivos.py')),
            'verification_script_sha256':sha256_file(Path('src/verificar_preparo_definitivos.py')),
            'git_revision':os.environ.get('ACR_SOURCE_REVISION', 'public-source-snapshot'),
            'versions':{name:importlib.metadata.version(name) for name in ('torch','numpy','librosa','soundfile','mir_eval')},
            'python':platform.python_version(),'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0) if config['device']=='cuda' else None,
            'normalizer':read_json(Path(prep)/f'fold{fold}'/'normalizer.json'),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark}
    return json.loads(json.dumps(result))


def train_one(config, model_name, fold, prep, manifests, output, resume=False, stop_file=None):
    # Checagens ocorrem antes de qualquer atualização do modelo.
    records,index,norm,_=verify_preparation(manifests,prep,fold)
    cfg=run_config(config,model_name,fold,prep,manifests);p=cfg['parameters'];out=Path(output)
    torch.set_num_threads(p['torch_num_threads'])
    device=torch.device(p['device'])
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA indisponível')
    torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(p['seed'])
    cls=CLASSES_25 if model_name.endswith('25') else CLASSES_169
    model=(TemporalCNN25(CNNConfig(),144,len(cls)) if model_name.startswith('cnn') else BTC(len(cls))).to(device)
    if sum(x.numel() for x in model.parameters()) != cfg['parameter_count']: raise ValueError('Arquitetura divergente')
    optimizer=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'],betas=tuple(p['adam_betas']),eps=p['adam_eps'])
    gen=torch.Generator().manual_seed(p['seed'])
    train=FoldWindows(records['train'],index,prep,fold,'train',cfg['projection'],norm,p['core_frames'],p['context_frames'])
    val=FoldWindows(records['val'],index,prep,fold,'val',cfg['projection'],norm,p['core_frames'],p['context_frames'])
    loader=DataLoader(train,batch_size=p['batch_size'],shuffle=True,num_workers=0,generator=gen)
    if resume:
        if read_json(out/'config.json')!=cfg: raise ValueError('Configuração incompatível com retomada')
        state=torch.load(out/'last.pt',map_location=device,weights_only=False)
        if state['config_sha256']!=sha256_file(out/'config.json'): raise ValueError('Checkpoint incompatível')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'].cpu());np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        gen.set_state(state['generator_rng'].cpu());history=state['history'];best=state['best'];best_epoch=state['best_epoch'];start=state['epoch']+1
        best_model=state['best_model']
        best_validation=state['best_validation']
        atomic_save({'model':best_model,'epoch':best_epoch,'config_sha256':sha256_file(out/'config.json'),
                     'projection_version':cfg['projection_version'],'classes':list(cls)},out/'best.pt')
        write_json(out/'best_validation.json',best_validation)
    else:
        out.mkdir(parents=True,exist_ok=False);write_json(out/'config.json',cfg)
        history=[];best=-1.;best_epoch=0;start=1;best_model=None;best_validation=None
    started=time.perf_counter()
    for epoch in range(start,p['epochs']+1):
        tic=time.perf_counter();model.train();total=0.;count=0
        for x,y,mask in loader:
            x,y,mask=x.to(device),y.to(device),mask.to(device);n=int(mask.sum())
            if not n: continue
            optimizer.zero_grad(set_to_none=True);loss=masked_cross_entropy(model(x),y,mask)
            if not torch.isfinite(loss): raise ValueError('Perda não finita')
            loss.backward();optimizer.step();total+=float(loss.detach())*n;count+=n
        if not count:raise ValueError('Nenhum frame válido')
        report,_=validation(model,records['val'],val,cfg['projection'],cls,norm)
        score=report['aggregate']['micro']['wcsr']
        if score is None:raise ValueError('Validação sem cobertura')
        if score>best:
            best=score;best_epoch=epoch
            best_model={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            best_validation=report
        history.append({'epoch':epoch,'train_loss':total/count,'valid_frames':count,'validation_loss':report['loss'],
                        'validation_wcsr':score,'elapsed_s':time.perf_counter()-tic})
        atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'history':history,
                     'best':best,'best_epoch':best_epoch,'best_model':best_model,'best_validation':best_validation,'torch_rng':torch.get_rng_state(),
                     'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                     'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'generator_rng':gen.get_state(),
                     'config_sha256':sha256_file(out/'config.json')},out/'last.pt')
        atomic_save({'model':best_model,'epoch':best_epoch,'config_sha256':sha256_file(out/'config.json'),
                     'projection_version':cfg['projection_version'],'classes':list(cls)},out/'best.pt')
        write_json(out/'best_validation.json',best_validation)
        write_json(out/'history.json',history)
        print(f'{model_name} fold={fold} epoch={epoch}/{p["epochs"]} loss={total/count:.6f} val_loss={report["loss"]:.6f} wcsr={score:.6f} time={history[-1]["elapsed_s"]:.1f}s',flush=True)
        if stop_file is not None and Path(stop_file).exists():
            train.close();val.close();return False
    write_json(out/'completed.json',{'best_epoch':best_epoch,'best_wcsr':best,'epochs':p['epochs'],
               'elapsed_current_process_s':time.perf_counter()-started,'sum_epoch_s':sum(h['elapsed_s'] for h in history),
               'config_sha256':sha256_file(out/'config.json'),'best_sha256':sha256_file(out/'best.pt')})
    train.close();val.close();return True

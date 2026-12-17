"""Inferência em áudio externo com os artefatos de desenvolvimento do fold 0."""
from dataclasses import asdict
import ast
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
import torch

from .btc import BTC, BTCConfig
from .cnn25 import CNNConfig, TemporalCNN25
from .dataset import sha256_file
from .features import LogCQTConfig, extract_log_cqt, read_audio
from .labels import CLASSES_25, CLASSES_169, PROJECTION_169_VERSION, PROJECTION_169_LEGACY_VERSION
from .logcqt_experiment import predict

# Identificação imutável dos quatro artefatos históricos, não uma autorização
# genérica para ignorar divergências de código.


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _load_definitive(model_name, run, cfg, device):
    """Pacote definitivo: versão/classe/artefatos fixados no checkpoint."""
    if cfg.get('model_name') != model_name:
        raise ValueError('Modelo não corresponde à configuração')
    classes = CLASSES_25 if model_name.endswith('25') else CLASSES_169
    expected_version = 'triade-completa-v1' if model_name.endswith('25') else PROJECTION_169_VERSION
    if (cfg.get('projection_version') != expected_version or cfg.get('classes') != list(classes)
            or cfg.get('features') != asdict(LogCQTConfig())):
        raise ValueError('Vocabulário ou features divergentes')
    summary = _read_json(run/'completed.json')
    if summary['config_sha256'] != sha256_file(run/'config.json') or summary['best_sha256'] != sha256_file(run/'best.pt'):
        raise ValueError('Hash do pacote definitivo divergente')
    base = Path(__file__).resolve().parents[2]
    for filename,digest in cfg['code_sha256'].items():
        if sha256_file(base/filename) != digest: raise ValueError('Código da execução divergente: '+filename)
    if cfg['executor_sha256'] != sha256_file(base/'src/experimentos_definitivos.py'):
        raise ValueError('Executor divergente')
    if (cfg.get('preparation_script_sha256') != sha256_file(base/'src/preparar_experimentos_definitivos.py') or
        cfg.get('verification_script_sha256') != sha256_file(base/'src/verificar_preparo_definitivos.py')):
        raise ValueError('Ferramentas de preparo divergentes')
    model = TemporalCNN25(CNNConfig(),144,len(classes)) if model_name.startswith('cnn') else BTC(len(classes))
    checkpoint = torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if (checkpoint.get('projection_version') != expected_version or checkpoint.get('classes') != list(classes)
        or checkpoint.get('epoch') != summary['best_epoch'] or checkpoint.get('config_sha256') != summary['config_sha256']):
        raise ValueError('Checkpoint definitivo incompatível')
    model.load_state_dict(checkpoint['model'],strict=True);model.to(device).eval()
    norm=cfg['normalizer']; params=cfg['parameters']
    if norm['std'] < 1e-8 or not math.isfinite(norm['mean']) or not math.isfinite(norm['std']):
        raise ValueError('Normalizador inválido')
    return model,norm,classes,{'model':model_name,'run':run.name,'checkpoint':'best.pt',
        'checkpoint_sha256':summary['best_sha256'],'checkpoint_epoch':checkpoint['epoch'],
        'config_sha256':summary['config_sha256'],'manifest_sha256':cfg['manifest_sha256'],
        'fold':cfg['fold'],'projection':cfg['projection'],'projection169_version':cfg['projection_version'] if len(classes)==169 else None,
        'classes':list(classes),'features':cfg['features'],'normalizer':norm,
        'core_frames':params['core_frames'],'context_frames':params['context_frames'],
        'batch_size':params['batch_size'],'device':str(device),'versions':cfg['versions'],
        'integrity_note':'Hashes identificam artefatos; não autenticam sua origem.'}


def load_bundle(model_name, run, cache_metadata=None, device='auto'):
    if model_name not in ('cnn25','cnn169','btc25','btc169'): raise ValueError('Modelo desconhecido')
    if device not in ('auto','cpu','cuda'): raise ValueError('Dispositivo inválido')
    if device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA indisponível')
    device='cuda' if device=='auto' and torch.cuda.is_available() else ('cpu' if device=='auto' else device)
    cfg=_read_json(Path(run)/'config.json')
    if 'model_name' not in cfg: raise ValueError('Somente checkpoints definitivos são aceitos')
    return _load_definitive(model_name,Path(run),cfg,device)


def infer_audio(path, model, norm, classes, provenance):
    path = Path(path)
    if path.suffix.lower() not in ('.wav', '.flac', '.mp3'):
        raise ValueError('Formato não suportado; use WAV, FLAC ou MP3')
    try:
        audio, info = read_audio(path, provenance['features']['sample_rate'])
    except Exception as exc:
        raise ValueError(f'Não foi possível ler o áudio; verifique arquivo e decodificador: {exc}') from exc
    data = extract_log_cqt(audio, LogCQTConfig(**provenance['features']))
    times = np.asarray(data['times_s'])
    if not len(times) or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError('Grade temporal inválida')
    expected = np.arange(len(times))*provenance['features']['hop']/provenance['features']['sample_rate']
    if not np.allclose(times, expected, rtol=0, atol=1e-12) or times[-1] + provenance['features']['hop']/provenance['features']['sample_rate'] < info['original_duration_s'] - 1e-9:
        raise ValueError('Grade de frames incompleta ou incompatível com o áudio')
    pred = predict(model, {'audio_header': {'duration': info['original_duration_s']}}, data, norm, classes,
                   core=provenance['core_frames'], batch_size=provenance['batch_size'])
    if not pred or pred[0]['start_time'] != 0 or pred[-1]['end_time'] != info['original_duration_s'] or any(a['end_time'] != b['start_time'] for a, b in zip(pred, pred[1:])):
        raise ValueError('A predição não cobre o áudio continuamente')
    return pred, {**info, 'audio_sha256': sha256_file(path), 'frames': int(np.sum(times < info['original_duration_s']))}

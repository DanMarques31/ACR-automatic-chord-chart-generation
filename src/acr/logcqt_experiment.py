"""Desenvolvimento de CNNs com log-CQT; sem acesso a teste ou dados originais para escrita."""
from collections import Counter, OrderedDict
from dataclasses import asdict
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .cnn25 import CNNConfig, TemporalCNN25, masked_cross_entropy
from .dataset import sha256_file
from .evaluation import EvaluationConfig, aggregate_results, evaluate_record, prediction_from_frames
from .features import LogCQTConfig, extract_log_cqt, read_audio
from .labels import CLASSES_25, CLASSES_169, PROJECTION_169_VERSION
from .supervised_data import load_development_records
from .temporal import align_frames

SCHEME = 'chordformer-77bec513-guarded-v1'
MANIFEST_HASH = '92e1392a9d18a6a86ff9544d0e1f5f8b44972f21925cafad53e86d946be79358'
FEATURES = LogCQTConfig()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def prepare_targets(records, acoustic_root, output):
    """Reconstrói alvos v2 separadamente, sem reler áudio ou calcular features."""
    acoustic_root, output = Path(acoustic_root), Path(output)
    if output.exists(): raise ValueError('Destino de alvos já existe')
    check_cache(records, acoustic_root)
    output.mkdir(parents=True)
    for row in records['train'] + records['val']:
        source = acoustic_root / row['id']
        times = np.load(source/'times_s.npy', allow_pickle=False)
        data = align_frames(row['annotations_original'], row['audio_header']['duration'], times, ('quality169',))
        folder = output / row['id']; folder.mkdir()
        for key in ('target_quality169', 'valid_quality169'):
            np.save(folder/(key+'.npy'), data[key], allow_pickle=False)
        save_json(folder/'metadata.json', {'projection169_version': PROJECTION_169_VERSION,
            'source_times_sha256': sha256_file(source/'times_s.npy'),
            'target_sha256': sha256_file(folder/'target_quality169.npy'),
            'valid_sha256': sha256_file(folder/'valid_quality169.npy')})
    save_json(output/'complete.json', {'projection169_version': PROJECTION_169_VERSION,
              'manifest_sha256': MANIFEST_HASH, 'acoustic_complete_sha256': sha256_file(acoustic_root/'complete.json'),
              'train':len(records['train']), 'val':len(records['val'])})


def check_cache(records, root, projection=None, targets_root=None):
    root = Path(root)
    complete = json.loads((root / 'complete.json').read_text(encoding='utf-8'))
    if projection == 'quality169' and targets_root is None and complete.get('projection169_version') != PROJECTION_169_VERSION:
        raise ValueError('Alvos quality169 são legados ou de versão diferente; cache v2 necessário')
    if projection == 'quality169' and targets_root is not None:
        target_complete = json.loads((Path(targets_root)/'complete.json').read_text(encoding='utf-8'))
        if (target_complete.get('projection169_version') != PROJECTION_169_VERSION or
            target_complete.get('manifest_sha256') != MANIFEST_HASH or
            target_complete.get('acoustic_complete_sha256') != sha256_file(root/'complete.json')):
            raise ValueError('Cache de alvos v2 incompatível com manifesto ou cache acústico')
    if complete['manifest_sha256'] != MANIFEST_HASH or complete['features'] != asdict(FEATURES):
        raise ValueError('Cache incompatível')
    for row in records['train'] + records['val']:
        folder = root / row['id']
        meta = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if projection == 'quality169' and targets_root is None and meta.get('projection169_version') != PROJECTION_169_VERSION:
            raise ValueError('Alvos quality169 sem identificação de versão v2')
        if projection == 'quality169' and targets_root is not None:
            tf = Path(targets_root)/row['id']
            tm = json.loads((tf/'metadata.json').read_text(encoding='utf-8'))
            if (tm.get('projection169_version') != PROJECTION_169_VERSION or
                tm.get('source_times_sha256') != sha256_file(folder/'times_s.npy') or
                tm.get('target_sha256') != sha256_file(tf/'target_quality169.npy') or
                tm.get('valid_sha256') != sha256_file(tf/'valid_quality169.npy')):
                raise ValueError('Alvos v2 alterados ou incompatíveis')
        if (meta['id'] != row['id'] or meta['split'] != row['evaluation_context']['split']
                or meta['features'] != asdict(FEATURES)
                or meta['duration'] != row['audio_header']['duration']):
            raise ValueError('Contexto de cache divergente')
        if sha256_file(row['audio_path']) != meta['audio_sha256']:
            raise ValueError('Áudio original diverge do cache')
        for key, digest in meta['files_sha256'].items():
            if sha256_file(folder/(key+'.npy')) != digest:
                raise ValueError('Cache alterado')


def fit_normalizer(train, root):
    """Média e desvio globais por elemento, ajustados apenas no treino."""
    count = 0
    total = 0.
    squares = 0.
    for row in train:
        x = np.load(Path(root)/row['id']/'log_cqt.npy', mmap_mode='r', allow_pickle=False)
        count += x.size
        total += np.sum(x, dtype=np.float64)
        squares += np.sum(np.square(x, dtype=np.float64), dtype=np.float64)
    mean = total / count
    std = np.sqrt(max(0., squares / count - mean**2))
    if not np.isfinite(std) or std < 1e-8:
        raise ValueError('Normalizador inválido')
    return {'mean': float(mean), 'std': float(std), 'elements': count,
            'training_recordings': len(train), 'scope': 'fold0 eligible train only'}


class Windows(Dataset):
    def __init__(self, rows, root, projection, normalizer, core=108, context=6, targets_root=None):
        self.root, self.projection = Path(root), projection
        if targets_root is not None and projection != 'quality169':
            raise ValueError('Cache de alvos externo somente para quality169')
        self.targets_root = Path(targets_root) if targets_root is not None else None
        self.mean, self.std = normalizer['mean'], normalizer['std']
        self.core, self.context = core, context
        self.open = OrderedDict()
        self.index = []
        for row in rows:
            meta = json.loads((self.root/row['id']/'metadata.json').read_text(encoding='utf-8'))
            target_meta = (json.loads((self.targets_root/row['id']/'metadata.json').read_text(encoding='utf-8'))
                           if self.targets_root is not None else meta)
            if projection == 'quality169' and target_meta.get('projection169_version') != PROJECTION_169_VERSION:
                raise ValueError('Alvos quality169 incompatíveis com a projeção v2')
            self.index.extend((row['id'], start) for start in range(0, meta['frames'], core))

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _close_arrays(arrays):
        for array in arrays.values():
            if getattr(array, '_mmap', None) is not None:
                array._mmap.close()

    def close(self):
        for arrays in self.open.values():
            self._close_arrays(arrays)
        self.open.clear()

    def get(self, ident):
        if ident not in self.open:
            folder = self.root/ident
            self.open[ident] = {k: np.load(((self.targets_root/ident) if self.targets_root is not None and k.startswith(('target_', 'valid_')) else folder)/(k+'.npy'), mmap_mode='r', allow_pickle=False)
                                for k in ('log_cqt', 'times_s', 'target_'+self.projection, 'valid_'+self.projection)}
            if len(self.open) > 2:
                _, arrays = self.open.popitem(last=False)
                self._close_arrays(arrays)
        self.open.move_to_end(ident)
        return self.open[ident]

    def __getitem__(self, index):
        ident, start = self.index[index]
        data = self.get(ident)
        x = data['log_cqt']
        length = self.core + 2*self.context
        # Zero é a média após a normalização; bordas da gravação são preenchidas.
        features = np.zeros((144, length), dtype=np.float32)
        left, right = max(0, start-self.context), min(x.shape[1], start+self.core+self.context)
        offset = left-(start-self.context)
        features[:, offset:offset+right-left] = (x[:, left:right]-self.mean)/self.std
        target = np.full(length, -1, dtype=np.int64)
        mask = np.zeros(length, dtype=bool)
        end = min(start+self.core, x.shape[1])
        target[self.context:self.context+end-start] = data['target_'+self.projection][start:end]
        mask[self.context:self.context+end-start] = data['valid_'+self.projection][start:end]
        return torch.from_numpy(features), torch.from_numpy(target), torch.from_numpy(mask)


def predict(model, row, data, normalization, classes, core=108, batch_size=16):
    x = data['log_cqt']
    duration = row['audio_header']['duration']
    times = np.asarray(data['times_s'])
    valid_length = int(np.searchsorted(times, duration, side='left'))
    labels = []
    context = model.config.context
    starts = list(range(0, valid_length, core))
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch = []
            for start in starts[i:i+batch_size]:
                v = np.zeros((144, core+2*context), dtype=np.float32)
                a, b = max(0, start-context), min(x.shape[1], start+core+context)
                offset = a-(start-context)
                v[:, offset:offset+b-a] = (x[:, a:b]-normalization['mean'])/normalization['std']
                batch.append(v)
            logits = model(torch.from_numpy(np.stack(batch)).to(device))
            if not torch.isfinite(logits).all():
                raise ValueError('Predição com NaN ou infinito')
            ids = logits[:, :, context:context+core].argmax(dim=1).cpu().numpy()
            for start, values in zip(starts[i:i+batch_size], ids):
                labels.extend(classes[int(v)] for v in values[:min(core, valid_length-start)])
    return prediction_from_frames(times[:valid_length], labels, duration)


def validation(model, rows, dataset, projection, classes, norm, with_confusion=False):
    reports, common_reports, confusion = [], [], np.zeros((len(classes), len(classes)), dtype=np.float64)
    indices = {name: i for i, name in enumerate(classes)}
    config = EvaluationConfig(projection, 'exact' if projection == 'quality169' else 'majmin')
    loss_sum = count = 0
    model.eval()
    device = next(model.parameters()).device
    # Perda por frame com mesmo contexto de inferência, sem acesso à máscara na predição.
    val_loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    with torch.no_grad():
        for x, y, mask in val_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            n = int(mask.sum())
            if n:
                loss = masked_cross_entropy(model(x), y, mask)
                if not torch.isfinite(loss):
                    raise ValueError('Perda de validação não finita')
                loss_sum += float(loss)*n
                count += n
    for row in rows:
        pred = predict(model, row, dataset.get(row['id']), norm, classes)
        report = evaluate_record(row, pred, config=config, return_segments=with_confusion)
        if with_confusion and projection == 'quality169':
            common_reports.append(evaluate_record(row, pred, config=EvaluationConfig('baseline25', 'common169')))
        if with_confusion:
            for segment in report.pop('segments'):
                if segment['mask_reason'] is None and segment['prediction'] is not None:
                    confusion[indices[segment['reference']], indices[segment['prediction']]] += segment['end_time']-segment['start_time']
        reports.append(report)
    if not count:
        raise ValueError('Validação sem supervisão')
    result = {'loss': loss_sum/count, 'aggregate': aggregate_results(reports), 'recordings': reports}
    if common_reports:
        result['common25'] = {'aggregate': aggregate_results(common_reports), 'recordings': common_reports}
    return result, confusion

"""Features acústicas independentes das referências e de suas máscaras."""
from dataclasses import dataclass, asdict
from pathlib import Path
import platform

import librosa
import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 22050
    hop: int = 512
    fmin: float = 32.70319566257483
    n_bins: int = 84
    bins_per_octave: int = 12
    rms_window: int = 4096
    tuning: float = 0.0
    window: str = 'hann'
    filter_scale: float = 1.0
    filter_norm: int = 1
    sparsity: float = 0.01
    scale: bool = True
    pad_mode: str = 'constant'
    res_type: str = 'soxr_hq'
    chroma_epsilon: float = 1e-8

    def __post_init__(self):
        if min(self.sample_rate, self.hop, self.n_bins, self.rms_window) <= 0:
            raise ValueError('Parâmetros de tamanho devem ser positivos')
        if self.bins_per_octave <= 0 or self.bins_per_octave % 12:
            raise ValueError('Resolução espectral deve ser múltipla de 12')
        if self.fmin <= 0 or self.filter_scale <= 0 or self.chroma_epsilon <= 0:
            raise ValueError('Frequência, escala e epsilon devem ser positivos')


def read_audio(path, sample_rate):
    audio, original_sr = sf.read(Path(path), dtype='float32', always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Áudio vazio ou com amostras não finitas')
    meta = {'original_samples': len(audio), 'original_sr': original_sr,
            'original_channels': audio.shape[1], 'original_duration_s': len(audio)/original_sr}
    mono = audio.mean(axis=1)
    if original_sr != sample_rate:
        mono = librosa.resample(mono, orig_sr=original_sr, target_sr=sample_rate, res_type='soxr_hq')
    meta.update(processed_samples=len(mono), processed_sr=sample_rate,
                processed_duration_s=len(mono)/sample_rate)
    return mono, meta


def extract_features(audio, config):
    cqt = librosa.cqt(audio, sr=config.sample_rate, hop_length=config.hop,
                      fmin=config.fmin, n_bins=config.n_bins,
                      bins_per_octave=config.bins_per_octave, tuning=config.tuning,
                      window=config.window, filter_scale=config.filter_scale,
                      norm=config.filter_norm, sparsity=config.sparsity, scale=config.scale,
                      pad_mode=config.pad_mode, res_type=config.res_type)
    magnitude = np.abs(cqt).astype(np.float32)
    raw = librosa.feature.chroma_cqt(C=magnitude, sr=config.sample_rate,
                                     hop_length=config.hop, fmin=config.fmin,
                                     n_chroma=12, bins_per_octave=config.bins_per_octave,
                                     norm=None, threshold=0.0)
    norm = np.linalg.norm(raw, axis=0, keepdims=True)
    chroma = np.divide(raw, norm, out=np.zeros_like(raw), where=norm > config.chroma_epsilon)
    rms = librosa.feature.rms(y=audio, frame_length=config.rms_window,
                              hop_length=config.hop, center=True, pad_mode=config.pad_mode)[0]
    if len(rms) != chroma.shape[1]: raise ValueError('Grades RMS/CQT divergentes')
    log_rms = 20*np.log10(np.maximum(rms, 1e-8))
    result = {'cqt_magnitude': magnitude, 'chroma_raw': raw, 'chroma_l2': chroma,
              'log_rms_db': log_rms.astype(np.float32),
              'times_s': np.arange(chroma.shape[1], dtype=float)*config.hop/config.sample_rate}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Features não finitas')
    return result


def feature_metadata(config):
    return {'config': asdict(config), 'librosa': librosa.__version__,
            'python': platform.python_version(),
            'soundfile': sf.__version__, 'numpy': np.__version__,
            'centered': True, 'mono': 'mean over channels', 'dtype': 'float32',
            'normalization': 'L2 per chroma frame; no corpus-fitted statistics',
            'rms': 'unwindowed temporal RMS; not standardized in this pilot'}


@dataclass(frozen=True)
class LogCQTConfig:
    sample_rate: int = 22050
    hop: int = 2048
    fmin: float = 32.70319566257483
    n_bins: int = 144
    bins_per_octave: int = 24
    tuning: float = 0.0
    epsilon: float = 1e-6


def extract_log_cqt(audio, config=None):
    """Log natural da magnitude; grade centrada e independente dos rótulos."""
    config = config or LogCQTConfig()
    magnitude = np.abs(librosa.cqt(
        audio, sr=config.sample_rate, hop_length=config.hop,
        fmin=config.fmin, n_bins=config.n_bins,
        bins_per_octave=config.bins_per_octave, tuning=config.tuning,
        window='hann', pad_mode='constant'))
    features = np.log(magnitude + config.epsilon).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError('Log-CQT não finita')
    return {'log_cqt': features,
            'times_s': np.arange(features.shape[1], dtype=np.float64) * config.hop / config.sample_rate}

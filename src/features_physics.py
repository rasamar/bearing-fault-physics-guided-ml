"""
Módulo de extração de atributos físicos para diagnóstico de falhas em rolamentos.

Implementa o cálculo das frequências características de defeito a partir da
geometria do rolamento e a extração de energia espectral via análise de envelope.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt, hilbert


@dataclass(frozen=True)
class BearingGeometry:
    """Parâmetros geométricos de um rolamento de elementos rolantes."""

    num_balls: int          # Número de esferas/roletes (n)
    ball_diameter: float    # Diâmetro do elemento rolante (d) [mm]
    pitch_diameter: float   # Diâmetro primitivo / gaiola (D) [mm]
    contact_angle_deg: float = 0.0  # Ângulo de contato (theta) [graus]

    def defect_frequencies(self, shaft_rpm: float) -> dict[str, float]:
        """
        Calcula as frequências características de defeito em Hz para uma rotação.

        Args:
            shaft_rpm: Velocidade de rotação do eixo em RPM.

        Returns:
            Dicionário com as frequências BPFO, BPFI, BSF e FTF em Hz.
        """
        fr = shaft_rpm / 60.0  # Frequência de rotação do eixo (Hz)
        ratio = (self.ball_diameter / self.pitch_diameter) * np.cos(
            np.radians(self.contact_angle_deg)
        )

        ftf = 0.5 * fr * (1.0 - ratio)
        bpfo = 0.5 * self.num_balls * fr * (1.0 - ratio)
        bpfi = 0.5 * self.num_balls * fr * (1.0 + ratio)
        bsf = (self.pitch_diameter / (2.0 * self.ball_diameter)) * fr * (1.0 - ratio**2)

        return {
            "FTF": float(ftf),
            "BPFO": float(bpfo),
            "BPFI": float(bpfi),
            "BSF": float(bsf),
        }


def compute_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    bandpass: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula o espectro de envelope de um sinal de vibração usando Transformada de Hilbert.

    Args:
        signal: Sinal temporal de aceleração (1D).
        fs: Frequência de amostragem em Hz.
        bandpass: Tupla (f_low, f_high) em Hz para filtragem passa-banda opcional.

    Returns:
        freqs: Vetor de frequências (Hz).
        amplitudes: Magnitude normalizada do espectro de envelope.
    """
    x = signal - np.mean(signal)

    if bandpass is not None:
        nyq = 0.5 * fs
        low, high = bandpass[0] / nyq, bandpass[1] / nyq
        b, a = butter(N=4, Wn=[low, high], btype="band")
        x = filtfilt(b, a, x)

    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_ac = envelope - np.mean(envelope)

    n = len(envelope_ac)
    fft_vals = np.fft.rfft(envelope_ac)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amplitudes = (2.0 / n) * np.abs(fft_vals)

    return freqs, amplitudes


def extract_defect_band_features(
    freqs: np.ndarray,
    amplitudes: np.ndarray,
    defect_freqs: dict[str, float],
    tolerance_hz: float = 3.0,
    harmonics: int = 3,
) -> dict[str, float]:
    """
    Extrai a amplitude máxima nas bandas dos harmônicos das frequências de defeito.

    Args:
        freqs: Vetor de frequências do espectro de envelope (Hz).
        amplitudes: Magnitudes do espectro de envelope.
        defect_freqs: Dicionário com FTF, BPFO, BPFI e BSF (Hz).
        tolerance_hz: Janela de tolerância em torno de cada frequência teórica.
        harmonics: Número de harmônicos avaliados por frequência característica.

    Returns:
        Dicionário de atributos físicos prontos para entrada no modelo híbrido.
    """
    features: dict[str, float] = {}

    for name, f0 in defect_freqs.items():
        harmonic_peaks = []
        for h in range(1, harmonics + 1):
            target = h * f0
            mask = (freqs >= target - tolerance_hz) & (freqs <= target + tolerance_hz)
            peak = float(np.max(amplitudes[mask])) if np.any(mask) else 0.0
            features[f"{name}_H{h}_peak"] = peak
            harmonic_peaks.append(peak)

        features[f"{name}_energy_sum"] = float(np.sum(np.square(harmonic_peaks)))

    return features

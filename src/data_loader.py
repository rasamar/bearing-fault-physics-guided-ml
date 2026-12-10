"""
Módulo de carregamento e segmentação de sinais de vibração do dataset CWRU.

Lê arquivos MATLAB (.mat) da Case Western Reserve University, extrai o canal
de aceleração desejado (DE, FE ou BA) e realiza o janelamento respeitando
fronteiras de registros e condições de carga para evitar vazamento de dados.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.io import loadmat


# Mapeamento padrão das classes do dataset CWRU
CLASS_MAP: dict[str, int] = {
    "Normal": 0,
    "InnerRace": 1,   # IR - Pista interna (BPFI)
    "Ball": 2,        # B  - Elemento rolante (BSF)
    "OuterRace": 3,   # OR - Pista externa (BPFO)
}


@dataclass(frozen=True)
class CWRURecord:
    """Metadados de um arquivo .mat individual da bancada CWRU."""

    record_id: str          # Ex.: "97", "105", "130"
    file_path: Path         # Caminho para o arquivo .mat
    fault_type: str         # "Normal", "InnerRace", "Ball" ou "OuterRace"
    fault_diameter_mils: int  # 0 (Normal), 7, 14 ou 21 mils
    load_hp: int            # Carga do motor: 0, 1, 2 ou 3 HP
    rpm: float              # Rotação medida do eixo (ex.: 1797, 1772, 1750, 1730)
    fs: float = 12000.0     # Frequência de amostragem (12000 Hz ou 48000 Hz)
    channel: str = "DE"     # Acelerômetro: "DE" (Drive End), "FE" (Fan End), "BA" (Base)


def load_cwru_signal(file_path: Path, channel: str = "DE") -> tuple[np.ndarray, float | None]:
    """
    Carrega o vetor de aceleração e a rotação (se disponível) de um arquivo .mat CWRU.

    Os arquivos .mat da CWRU possuem chaves dinâmicas prefixadas pelo número do
    experimento (ex.: 'X097_DE_time', 'X105_FE_time', 'X105RPM').

    Args:
        file_path: Caminho do arquivo .mat.
        channel: Canal do sensor ('DE', 'FE' ou 'BA').

    Returns:
        signal: Array 1D float64 com o sinal temporal de vibração.
        rpm_from_file: Rotação lida do arquivo .mat, ou None se ausente.
    """
    mat_data = loadmat(file_path)
    target_suffix = f"_{channel.upper()}_time"

    signal = None
    rpm_from_file = None

    for key, value in mat_data.items():
        if key.startswith("__"):
            continue
        if key.endswith(target_suffix):
            signal = np.asarray(value, dtype=np.float64).squeeze()
        elif key.endswith("RPM"):
            rpm_from_file = float(np.asarray(value).squeeze())

    if signal is None:
        available_keys = [k for k in mat_data.keys() if not k.startswith("__")]
        raise KeyError(
            f"Canal '{target_suffix}' não encontrado em {file_path.name}. "
            f"Chaves disponíveis: {available_keys}"
        )

    return signal, rpm_from_file


def segment_signal(
    signal: np.ndarray,
    window_size: int = 2048,
    overlap_ratio: float = 0.0,
) -> np.ndarray:
    """
    Divide um sinal 1D contínuo em janelas de tamanho fixo.

    Args:
        signal: Sinal temporal 1D.
        window_size: Número de amostras por janela (ex.: 2048 amostras @ 12 kHz ≈ 0.17 s).
        overlap_ratio: Fração de sobreposição entre janelas consecutivas [0.0, 0.9].
                       Use 0.0 para conjuntos de validação/teste para evitar vazamento.

    Returns:
        Array 2D com formato (num_windows, window_size).
    """
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio deve estar no intervalo [0.0, 1.0).")

    if len(signal) < window_size:
        raise ValueError(
            f"Sinal muito curto ({len(signal)} amostras) para janela de {window_size}."
        )

    step = max(1, int(window_size * (1.0 - overlap_ratio)))
    starts = range(0, len(signal) - window_size + 1, step)
    windows = np.array([signal[i : i + window_size] for i in starts], dtype=np.float64)

    return windows


def split_records_by_load(
    records: list[CWRURecord],
    train_loads: tuple[int, ...],
    test_loads: tuple[int, ...],
) -> tuple[list[CWRURecord], list[CWRURecord]]:
    """
    Separa os metadados dos arquivos por condição de carga (HP) antes do janelamento.

    Garante que nenhuma amostra de uma condição de carga de teste apareça no treino
    (avaliação de generalização entre domínios operacionais).
    """
    overlap_loads = set(train_loads).intersection(set(test_loads))
    if overlap_loads:
        raise ValueError(f"Vazamento de domínio detectado nas cargas: {overlap_loads}")

    train_records = [r for r in records if r.load_hp in train_loads]
    test_records = [r for r in records if r.load_hp in test_loads]

    return train_records, test_records


def build_dataset_from_records(
    records: list[CWRURecord],
    window_size: int = 2048,
    overlap_ratio: float = 0.0,
    normalize_per_window: bool = False,
) -> dict[str, np.ndarray]:
    """
    Constrói os tensores X, y e metadados físicos a partir de uma lista de registros.

    Args:
        records: Lista de objetos CWRURecord já filtrados (treino ou teste).
        window_size: Tamanho da janela temporal.
        overlap_ratio: Sobreposição (recomendado > 0 apenas no treino).
        normalize_per_window: Se True, aplica z-score individual em cada janela.

    Returns:
        Dicionário contendo:
            - 'X': matriz de sinais (N, window_size)
            - 'y': rótulos inteiros das classes (N,)
            - 'rpm': rotação do eixo para cada janela (N,) — necessário para BPFO/BPFI/BSF/FTF
            - 'load_hp': carga do motor de cada janela (N,)
            - 'record_id': identificador do arquivo de origem (N,)
    """
    X_list, y_list, rpm_list, load_list, id_list = [], [], [], [], []

    for rec in records:
        if rec.fault_type not in CLASS_MAP:
            raise ValueError(f"Classe desconhecida: '{rec.fault_type}'")

        signal, rpm_file = load_cwru_signal(rec.file_path, channel=rec.channel)
        effective_rpm = rpm_file if rpm_file is not None else rec.rpm

        windows = segment_signal(
            signal=signal,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
        )

        if normalize_per_window:
            means = windows.mean(axis=1, keepdims=True)
            stds = windows.std(axis=1, keepdims=True) + 1e-8
            windows = (windows - means) / stds

        n_win = len(windows)
        X_list.append(windows)
        y_list.append(np.full(n_win, CLASS_MAP[rec.fault_type], dtype=np.int64))
        rpm_list.append(np.full(n_win, effective_rpm, dtype=np.float64))
        load_list.append(np.full(n_win, rec.load_hp, dtype=np.int64))
        id_list.append(np.full(n_win, rec.record_id, dtype=object))

    if not X_list:
        raise ValueError("Nenhum registro válido fornecido para construir o dataset.")

    return {
        "X": np.vstack(X_list),
        "y": np.concatenate(y_list),
        "rpm": np.concatenate(rpm_list),
        "load_hp": np.concatenate(load_list),
        "record_id": np.concatenate(id_list),
    }


if __name__ == "__main__":
    # Exemplo de uso demonstrando a separação rigorosa entre cargas de treino e teste
    sample_dir = Path("data/raw/cwru")

    example_catalog = [
        CWRURecord("97", sample_dir / "97.mat", "Normal", 0, load_hp=0, rpm=1797.0),
        CWRURecord("100", sample_dir / "100.mat", "Normal", 0, load_hp=3, rpm=1730.0),
        CWRURecord("105", sample_dir / "105.mat", "InnerRace", 7, load_hp=0, rpm=1797.0),
        CWRURecord("108", sample_dir / "108.mat", "InnerRace", 7, load_hp=3, rpm=1730.0),
    ]

    train_recs, test_recs = split_records_by_load(
        example_catalog, train_loads=(0, 1, 2), test_loads=(3,)
    )
    print(f"Registros de treino: {[r.record_id for r in train_recs]}")
    print(f"Registros de teste:  {[r.record_id for r in test_recs]}")

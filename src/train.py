"""
Pipeline experimental principal para comparação entre modelos puramente orientados
a dados (CNN 1D) e modelos híbridos físico-dados sob mudança de condição de carga.
"""

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import decimate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from src.cwru_catalog import get_cwru_catalog, download_cwru_files
from src.data_loader import (
    CLASS_MAP,
    CWRURecord,
    load_cwru_signal,
    segment_signal,
    split_records_by_load,
)
from src.features_physics import (
    BearingGeometry,
    compute_envelope_spectrum,
    extract_defect_band_features,
)
from src.models.hybrid_net import HybridBearingNet, ModelMode


TARGET_FS = 12000.0
CLASS_NAMES = [name for name, _ in sorted(CLASS_MAP.items(), key=lambda x: x[1])]


def set_seed(seed: int = 42) -> None:
    """Fixa sementes aleatórias para reprodutibilidade científica."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_windows_and_physics(
    records: list[CWRURecord],
    bearing: BearingGeometry,
    window_size: int = 2048,
    overlap_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Carrega os sinais, reamostra registros de 48 kHz para 12 kHz, segmenta em janelas
    e extrai o vetor de atributos físicos (BPFO, BPFI, BSF, FTF) de cada janela.
    """
    X_sig_list: list[np.ndarray] = []
    X_phys_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for rec in records:
        signal, rpm_file = load_cwru_signal(rec.file_path, channel=rec.channel)
        effective_rpm = rpm_file if rpm_file is not None else rec.rpm

        # Decimação anti-aliasing de 48 kHz -> 12 kHz para arquivos Normal Baseline
        if np.isclose(rec.fs, 48000.0):
            signal = decimate(signal, q=4, ftype="iir", zero_phase=True)
        elif not np.isclose(rec.fs, TARGET_FS):
            raise ValueError(f"Frequência de amostragem não suportada: {rec.fs} Hz")

        windows = segment_signal(
            signal=signal,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
        )

        # Frequências teóricas de defeito para a rotação deste registro
        defect_freqs = bearing.defect_frequencies(shaft_rpm=effective_rpm)

        # Extração dos atributos físicos por janela antes da normalização z-score
        phys_rows = []
        for win in windows:
            freqs, amps = compute_envelope_spectrum(
                signal=win,
                fs=TARGET_FS,
                bandpass=(500.0, 5500.0),  # Banda de ressonância estrutural do rolamento
            )
            feat_dict = extract_defect_band_features(
                freqs=freqs,
                amplitudes=amps,
                defect_freqs=defect_freqs,
                tolerance_hz=3.5,
                harmonics=3,
            )
            phys_rows.append(list(feat_dict.values()))

        # Normalização z-score por janela para entrada na CNN 1D
        means = windows.mean(axis=1, keepdims=True)
        stds = windows.std(axis=1, keepdims=True) + 1e-8
        windows_norm = (windows - means) / stds

        X_sig_list.append(windows_norm)
        X_phys_list.append(np.asarray(phys_rows, dtype=np.float64))
        y_list.append(np.full(len(windows), CLASS_MAP[rec.fault_type], dtype=np.int64))

    return np.vstack(X_sig_list), np.vstack(X_phys_list), np.concatenate(y_list)


def train_and_evaluate(
    mode: ModelMode,
    X_sig_train: np.ndarray,
    X_phys_train: np.ndarray,
    y_train: np.ndarray,
    X_sig_test: np.ndarray,
    X_phys_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Treina um modelo no modo especificado e avalia no domínio de carga de teste."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = TensorDataset(
        torch.tensor(X_sig_train, dtype=torch.float32),
        torch.tensor(X_phys_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(X_sig_test, dtype=torch.float32),
        torch.tensor(X_phys_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = HybridBearingNet(
        num_classes=len(CLASS_MAP),
        num_physics_features=X_phys_train.shape[1],
        mode=mode,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        for sig_b, phys_b, y_b in train_loader:
            sig_b, phys_b, y_b = sig_b.to(device), phys_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(sig_b, phys_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

    # Avaliação no conjunto de teste (carga não vista no treino)
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for sig_b, phys_b, y_b in test_loader:
            sig_b, phys_b = sig_b.to(device), phys_b.to(device)
            logits = model(sig_b, phys_b)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y_b.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    return {
        "mode": mode,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "report": classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def main() -> None:
    set_seed(42)

    # Geometria oficial do rolamento Drive End da bancada CWRU (SKF 6205-2RS)
    skf_6205 = BearingGeometry(
        num_balls=9,
        ball_diameter=7.94,
        pitch_diameter=39.04,
        contact_angle_deg=0.0,
    )

    # 1. Carrega catálogo e garante download dos arquivos .mat
    catalog = get_cwru_catalog(data_dir="data/raw/cwru", outer_race_centered_only=True)
    download_cwru_files(catalog)

    # 2. Divisão rigorosa por condição de carga (Treino: 0, 1, 2 HP | Teste: 3 HP)
    train_records, test_records = split_records_by_load(
        catalog, train_loads=(0, 1, 2), test_loads=(3,)
    )

    print("Extraindo janelas e atributos físicos de treino (overlap=0.5)...")
    X_sig_train, X_phys_train, y_train = prepare_windows_and_physics(
        train_records, bearing=skf_6205, window_size=2048, overlap_ratio=0.5
    )

    print("Extraindo janelas e atributos físicos de teste (overlap=0.0)...")
    X_sig_test, X_phys_test, y_test = prepare_windows_and_physics(
        test_records, bearing=skf_6205, window_size=2048, overlap_ratio=0.0
    )

    # 3. Escalonamento dos atributos físicos ajustado APENAS no treino (zero data leakage)
    scaler = StandardScaler()
    X_phys_train_scaled = scaler.fit_transform(X_phys_train)
    X_phys_test_scaled = scaler.transform(X_phys_test)

    print(
        f"\nResumo do Dataset | Treino: {len(y_train)} janelas | "
        f"Teste (3 HP): {len(y_test)} janelas | Atributos físicos: {X_phys_train.shape[1]}"
    )

    # 4. Estudo de ablação comparando as três abordagens
    for mode in ("physics_only", "cnn_only", "hybrid"):
        set_seed(42)
        res = train_and_evaluate(
            mode=mode,  # type: ignore[arg-type]
            X_sig_train=X_sig_train,
            X_phys_train=X_phys_train_scaled,
            y_train=y_train,
            X_sig_test=X_sig_test,
            X_phys_test=X_phys_test_scaled,
            y_test=y_test,
            epochs=35,
        )
        print("\n" + "=" * 65)
        print(
            f"MODELO: {mode.upper():<12} | Acurácia: {res['accuracy']:.4f} "
            f"| Macro F1: {res['macro_f1']:.4f}"
        )
        print("=" * 65)
        print(res["report"])
        print("Matriz de Confusão:")
        print(res["confusion_matrix"])


if __name__ == "__main__":
    main()

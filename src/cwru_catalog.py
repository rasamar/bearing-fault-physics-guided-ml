"""
Catálogo oficial completo dos arquivos .mat da Case Western Reserve University (CWRU)
para rolamentos Drive End (SKF 6205-2RS) nas severidades de 7, 14 e 21 mils
e cargas de 0 a 3 HP.
"""

from pathlib import Path
import urllib.request
from src.data_loader import CWRURecord


CWRU_BASE_URL = "https://engineering.case.edu/sites/default/files"

# Tuplas: (record_id, fault_type, diameter_mils, load_hp, approx_rpm, fs, position_note)
_CWRU_12K_DE_SPECS: list[tuple[str, str, int, int, float, float, str]] = [
    # --- Normal Baseline (gravados a 48 kHz) ---
    ("97",  "Normal", 0, 0, 1797.0, 48000.0, "baseline"),
    ("98",  "Normal", 0, 1, 1772.0, 48000.0, "baseline"),
    ("99",  "Normal", 0, 2, 1750.0, 48000.0, "baseline"),
    ("100", "Normal", 0, 3, 1730.0, 48000.0, "baseline"),

    # --- Inner Race (Pista Interna - BPFI) ---
    ("105", "InnerRace", 7,  0, 1797.0, 12000.0, "standard"),
    ("106", "InnerRace", 7,  1, 1772.0, 12000.0, "standard"),
    ("107", "InnerRace", 7,  2, 1750.0, 12000.0, "standard"),
    ("108", "InnerRace", 7,  3, 1730.0, 12000.0, "standard"),
    ("169", "InnerRace", 14, 0, 1797.0, 12000.0, "standard"),
    ("170", "InnerRace", 14, 1, 1772.0, 12000.0, "standard"),
    ("171", "InnerRace", 14, 2, 1750.0, 12000.0, "standard"),
    ("172", "InnerRace", 14, 3, 1730.0, 12000.0, "standard"),
    ("209", "InnerRace", 21, 0, 1797.0, 12000.0, "standard"),
    ("210", "InnerRace", 21, 1, 1772.0, 12000.0, "standard"),
    ("211", "InnerRace", 21, 2, 1750.0, 12000.0, "standard"),
    ("212", "InnerRace", 21, 3, 1730.0, 12000.0, "standard"),

    # --- Ball (Elemento Rolante - BSF) ---
    ("118", "Ball", 7,  0, 1797.0, 12000.0, "standard"),
    ("119", "Ball", 7,  1, 1772.0, 12000.0, "standard"),
    ("120", "Ball", 7,  2, 1750.0, 12000.0, "standard"),
    ("121", "Ball", 7,  3, 1730.0, 12000.0, "standard"),
    ("185", "Ball", 14, 0, 1797.0, 12000.0, "standard"),
    ("186", "Ball", 14, 1, 1772.0, 12000.0, "standard"),
    ("187", "Ball", 14, 2, 1750.0, 12000.0, "standard"),
    ("188", "Ball", 14, 3, 1730.0, 12000.0, "standard"),
    ("222", "Ball", 21, 0, 1797.0, 12000.0, "standard"),
    ("223", "Ball", 21, 1, 1772.0, 12000.0, "standard"),
    ("224", "Ball", 21, 2, 1750.0, 12000.0, "standard"),
    ("225", "Ball", 21, 3, 1730.0, 12000.0, "standard"),

    # --- Outer Race @6:00 (Centrada na zona de carga - BPFO) ---
    ("130", "OuterRace", 7,  0, 1797.0, 12000.0, "@6:00"),
    ("131", "OuterRace", 7,  1, 1772.0, 12000.0, "@6:00"),
    ("132", "OuterRace", 7,  2, 1750.0, 12000.0, "standard"),
    ("133", "OuterRace", 7,  3, 1730.0, 12000.0, "@6:00"),
    ("197", "OuterRace", 14, 0, 1797.0, 12000.0, "@6:00"),
    ("198", "OuterRace", 14, 1, 1772.0, 12000.0, "@6:00"),
    ("199", "OuterRace", 14, 2, 1750.0, 12000.0, "@6:00"),
    ("200", "OuterRace", 14, 3, 1730.0, 12000.0, "@6:00"),
    ("234", "OuterRace", 21, 0, 1797.0, 12000.0, "@6:00"),
    ("235", "OuterRace", 21, 1, 1772.0, 12000.0, "@6:00"),
    ("236", "OuterRace", 21, 2, 1750.0, 12000.0, "@6:00"),
    ("237", "OuterRace", 21, 3, 1730.0, 12000.0, "@6:00"),

    # --- Outer Race @3:00 (Ortogonal à zona de carga - BPFO) ---
    ("144", "OuterRace", 7,  0, 1797.0, 12000.0, "@3:00"),
    ("145", "OuterRace", 7,  1, 1772.0, 12000.0, "@3:00"),
    ("146", "OuterRace", 7,  2, 1750.0, 12000.0, "@3:00"),
    ("147", "OuterRace", 7,  3, 1730.0, 12000.0, "@3:00"),
    ("246", "OuterRace", 21, 0, 1797.0, 12000.0, "@3:00"),
    ("247", "OuterRace", 21, 1, 1772.0, 12000.0, "@3:00"),
    ("248", "OuterRace", 21, 2, 1750.0, 12000.0, "@3:00"),
    ("249", "OuterRace", 21, 3, 1730.0, 12000.0, "@3:00"),

    # --- Outer Race @12:00 (Oposta à zona de carga - BPFO) ---
    ("156", "OuterRace", 7,  0, 1797.0, 12000.0, "@12:00"),
    ("158", "OuterRace", 7,  1, 1772.0, 12000.0, "@12:00"),
    ("159", "OuterRace", 7,  2, 1750.0, 12000.0, "@12:00"),
    ("160", "OuterRace", 7,  3, 1730.0, 12000.0, "@12:00"),
    ("258", "OuterRace", 21, 0, 1797.0, 12000.0, "@12:00"),
    ("259", "OuterRace", 21, 1, 1772.0, 12000.0, "@12:00"),
    ("260", "OuterRace", 21, 2, 1750.0, 12000.0, "@12:00"),
    ("261", "OuterRace", 21, 3, 1730.0, 12000.0, "@12:00"),
]


def get_cwru_catalog(
    data_dir: Path | str = "data/raw/cwru",
    outer_race_centered_only: bool = True,
    channel: str = "DE",
) -> list[CWRURecord]:
    """
    Retorna a lista estruturada de objetos CWRURecord para o experimento.

    Args:
        data_dir: Diretório local onde os arquivos .mat serão armazenados.
        outer_race_centered_only: Se True, mantém apenas OuterRace @6:00 (padrão mais
                                  comum na literatura, balanceando as 3 severidades).
        channel: Canal do acelerômetro ('DE', 'FE' ou 'BA').
    """
    base_path = Path(data_dir)
    records: list[CWRURecord] = []

    for rec_id, fault, diam, load, rpm, fs, pos in _CWRU_12K_DE_SPECS:
        if outer_race_centered_only and fault == "OuterRace" and pos in ("@3:00", "@12:00"):
            continue

        records.append(
            CWRURecord(
                record_id=rec_id,
                file_path=base_path / f"{rec_id}.mat",
                fault_type=fault,
                fault_diameter_mils=diam,
                load_hp=load,
                rpm=rpm,
                fs=fs,
                channel=channel,
            )
        )

    return records


def download_cwru_files(records: list[CWRURecord]) -> None:
    """Baixa automaticamente os arquivos .mat ausentes do repositório oficial CWRU."""
    for rec in records:
        rec.file_path.parent.mkdir(parents=True, exist_ok=True)
        if rec.file_path.exists():
            continue

        url = f"{CWRU_BASE_URL}/{rec.record_id}.mat"
        print(f"Baixando {rec.record_id}.mat ({rec.fault_type}, {rec.fault_diameter_mils} mils, {rec.load_hp} HP)...")
        urllib.request.urlretrieve(url, rec.file_path)


if __name__ == "__main__":
    catalog = get_cwru_catalog(outer_race_centered_only=True)
    print(f"Total de arquivos no catálogo padrão (@6:00): {len(catalog)}")
    # Descomente a linha abaixo para baixar todos os 40 arquivos .mat automaticamente:
    # download_cwru_files(catalog)


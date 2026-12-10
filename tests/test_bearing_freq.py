"""Testes unitários para validação das frequências de defeito de rolamentos."""

import numpy as np
from src.features_physics import BearingGeometry


def test_skf_6205_defect_frequencies():
    """
    Valida as frequências normalizadas (ordens do eixo) para o rolamento SKF 6205-2RS
    utilizado na bancada da Case Western Reserve University (CWRU).

    Valores de referência CWRU (múltiplos da rotação do eixo):
    - BPFO: 3.5848 * fr
    - BPFI: 5.4152 * fr
    - FTF:  0.3983 * fr
    - BSF:  2.3567 * fr (ou 4.7135 * fr para 2x BSF)
    """
    skf_6205 = BearingGeometry(
        num_balls=9,
        ball_diameter=7.94,     # mm (0.3126 in)
        pitch_diameter=39.04,   # mm (1.537 in)
        contact_angle_deg=0.0,
    )

    rpm = 1800.0  # fr = 30 Hz
    fr = rpm / 60.0
    freqs = skf_6205.defect_frequencies(shaft_rpm=rpm)

    assert np.isclose(freqs["BPFO"] / fr, 3.5848, atol=1e-3)
    assert np.isclose(freqs["BPFI"] / fr, 5.4152, atol=1e-3)
    assert np.isclose(freqs["FTF"] / fr, 0.3983, atol=1e-3)
    assert np.isclose(freqs["BSF"] / fr, 2.3567, atol=1e-3)

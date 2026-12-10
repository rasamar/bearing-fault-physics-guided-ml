"""
Arquitetura Híbrida Físico-Dados (Physics-Guided 1D CNN) em PyTorch.

Combina um extrator convolucional unidimensional aplicado ao sinal temporal de
vibração com um ramo denso dedicado aos atributos físicos derivados da geometria
do rolamento e análise de envelope (BPFO, BPFI, BSF, FTF).
"""

from typing import Literal
import torch
import torch.nn as nn


ModelMode = Literal["hybrid", "cnn_only", "physics_only"]


class HybridBearingNet(nn.Module):
    """
    Rede neural híbrida de dupla entrada para diagnóstico de falhas em rolamentos.

    Args:
        num_classes: Número de classes de saída (padrão CWRU: 4).
        num_physics_features: Dimensão do vetor de atributos físicos de entrada.
        cnn_embedding_dim: Dimensão do vetor latente extraído pela CNN 1D.
        physics_embedding_dim: Dimensão do vetor latente projetado do ramo físico.
        dropout: Taxa de dropout aplicada nas camadas densas para evitar overfitting.
        mode: Modo de operação ('hybrid', 'cnn_only' ou 'physics_only') para ablação.
    """

    def __init__(
        self,
        num_classes: int = 4,
        num_physics_features: int = 16,
        cnn_embedding_dim: int = 64,
        physics_embedding_dim: int = 32,
        dropout: float = 0.3,
        mode: ModelMode = "hybrid",
    ) -> None:
        super().__init__()
        if mode not in ("hybrid", "cnn_only", "physics_only"):
            raise ValueError(f"Modo inválido: '{mode}'. Use 'hybrid', 'cnn_only' ou 'physics_only'.")

        self.mode = mode

        # 1. Ramo Temporal: CNN 1D com primeiro kernel largo para capturar impactos periódicos
        self.signal_encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=4, padding=30),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4, stride=4),

            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=16, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(in_channels=32, out_channels=cnn_embedding_dim, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(cnn_embedding_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(output_size=1),
            nn.Flatten(),
        )

        # 2. Ramo Físico: projeção não-linear dos atributos de envelope e frequências de defeito
        self.physics_encoder = nn.Sequential(
            nn.Linear(num_physics_features, physics_embedding_dim),
            nn.LayerNorm(physics_embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(physics_embedding_dim, physics_embedding_dim),
            nn.LayerNorm(physics_embedding_dim),
            nn.ReLU(inplace=True),
        )

        # 3. Dimensão de fusão conforme o modo experimental
        if self.mode == "hybrid":
            fusion_dim = cnn_embedding_dim + physics_embedding_dim
        elif self.mode == "cnn_only":
            fusion_dim = cnn_embedding_dim
        else:
            fusion_dim = physics_embedding_dim

        # 4. Cabeça de Classificação
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        signal: torch.Tensor,
        physics_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Propagação direta (forward pass).

        Args:
            signal: Tensor de vibração com shape (batch_size, window_size) ou
                    (batch_size, 1, window_size).
            physics_features: Tensor com shape (batch_size, num_physics_features).
                              Obrigatório nos modos 'hybrid' e 'physics_only'.

        Returns:
            logits: Tensor não-normalizado com shape (batch_size, num_classes).
        """
        if signal.ndim == 2:
            signal = signal.unsqueeze(1)  # (B, L) -> (B, 1, L)

        if self.mode in ("hybrid", "physics_only") and physics_features is None:
            raise ValueError(f"O modo '{self.mode}' exige o tensor 'physics_features'.")

        if self.mode == "hybrid":
            z_signal = self.signal_encoder(signal)
            z_phys = self.physics_encoder(physics_features)
            fused = torch.cat([z_signal, z_phys], dim=1)
        elif self.mode == "cnn_only":
            fused = self.signal_encoder(signal)
        else:
            fused = self.physics_encoder(physics_features)

        return self.classifier(fused)


if __name__ == "__main__":
    # Teste rápido de dimensões e compatibilidade entre os ramos
    batch_size = 8
    window_size = 2048
    n_phys_feats = 16  # Ex.: 4 frequências (FTF, BPFO, BPFI, BSF) x (3 harmônicos + 1 energia)

    dummy_signal = torch.randn(batch_size, window_size)
    dummy_physics = torch.randn(batch_size, n_phys_feats)

    for experiment_mode in ("hybrid", "cnn_only", "physics_only"):
        model = HybridBearingNet(
            num_classes=4,
            num_physics_features=n_phys_feats,
            mode=experiment_mode,  # type: ignore[arg-type]
        )
        logits = model(dummy_signal, dummy_physics)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"Modo: {experiment_mode:<12} | Output shape: {tuple(logits.shape)} "
            f"| Parâmetros treináveis: {total_params:,}"
        )

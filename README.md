# bearing-fault-physics-guided-ml
Manutenção preditiva de máquinas rotativas com modelos híbridos físico-dados (Python, SciPy, PyTorch).
# Manutenção Preditiva de Máquinas Rotativas com Modelos Híbridos Físico-Dados

Detecção e classificação de falhas em rolamentos a partir de sinais de vibração, combinando **atributos derivados da física do equipamento** com **Aprendizado Profundo (CNN 1D)** sob protocolos rigorosos de generalização entre condições operacionais.

## Problema e Motivação
Modelos puramente orientados a dados (*black-box*) costumam atingir alta acurácia quando treinados e testados na mesma condição de carga e rotação, mas sofrem queda brusca de desempenho ao serem aplicados em regimes diferentes ou em outra máquina. 

Este projeto investiga o ganho de **robustez e interpretabilidade** ao injetar conhecimento físico do domínio diretamente na arquitetura do modelo.

## Metodologia
1. **Bases de Dados:** *Case Western Reserve University* (CWRU) e *NASA/IMS Bearing Dataset*.
2. **Engenharia de Atributos Físicos:**
   - Cálculo teórico das frequências características de defeito a partir da geometria do rolamento: **BPFO** (pista externa), **BPFI** (pista interna), **BSF** (elemento rolante) e **FTF** (gaiola).
   - Demodulação por **Análise de Envelope** (Transformada de Hilbert) e **Curtose Espectral**.
3. **Modelagem Comparativa:**
   - *Baselines:* SVM, Random Forest e Gradient Boosting.
   - *Deep Learning puro:* Rede Convolucional Unidimensional (CNN 1D) sobre o sinal bruto/espectro.
   - *Modelo Híbrido:* Fusão de representações latentes da CNN 1D com o vetor de atributos físicos.
4. **Protocolo de Validação:** Separação estrita por condição de carga (HP), velocidade e bancada entre treino e teste (*zero data leakage*).

## Estrutura e Reprodutibilidade
```bash
# Clonar o repositório
git clone https://github.com
cd bearing-fault-physics-guided-ml

# Instalar dependências
pip install -e .

# Baixar e preparar os dados públicos
python src/data_loader.py --dataset cwru
```

## Autor
**Rafael Santos Margarido**  
Licenciado e Mestre em Física Aplicada (UFMS) | Tecnólogo em Construção de Edifícios | Pós-graduando em Computação Científica para a Indústria (IFSC).

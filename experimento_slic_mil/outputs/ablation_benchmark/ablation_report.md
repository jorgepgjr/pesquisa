# Relatório de Ablação SLIC & Benchmark das 5 Famílias MIL (5-Fold Cross-Validation)

## 1. Parâmetros do Experimento e Explicação

| Categoria | Parâmetro | Valor Utilizado | Explicação Simples |
| :--- | :--- | :---: | :--- |
| **Dataset** | `TCGA-RCC` | `36` lâminas (`12`/classe, `1`/paciente) | Subtipos `KIRC`, `KIRP` e `KICH` com zero vazamento de pacientes entre *folds*. |
| **Validação** | `5-Fold Stratified CV` | `5` folds (+ val interno `2`/classe) | Todas as 36 lâminas são avaliadas fora da amostra (*out-of-fold*), eliminando a alta variância de um split único de 6 lâminas. |
| **Extrator** | `ResNet-50 (layer3)` | `1024-d` (congelada, ImageNet) | Mesmo extrator fixo em todas as representações e famílias MIL (teste A/B controlado). |
| **Ordenação Espacial** | `Sort (y, x)` | Ativado em todas as *bags* | Ordena patches/superpixels por coordenadas espaciais para preservar vizinhança no `TransMIL` (PPEG 2D) e `MambaMIL`. |
| **Representações** | `Baseline + 4 SLIC` | `Grid`, `SLIC-500 (centroid/masked)`, `SLIC-1000`, `SLIC-1500` | Testa tanto o modo de recorte (`centroid_crop` vs. `masked_bbox`) quanto a granularidade (`500`, `1000`, `1500`). |
| **Famílias MIL** | `5 arquiteturas` | `ABMIL`, `CLAM-SB`, `DTFD-MIL`, `TransMIL`, `MambaMIL` | Avalia se os ganhos/trade-offs do SLIC se mantêm entre diferentes paradigmas de agregação MIL. |
| **Treinamento** | `Épocas / Otimizador / Scheduler` | `40` / `AdamW` / `CosineAnnealingLR` | `lr=2e-4` (ABMIL/CLAM/DTFD) e `lr=1e-4` (TransMIL/MambaMIL), `weight_decay=1e-4`, `grad_clip=5.0`, `CrossEntropyLoss` balanceada. |
| **Hardware** | `Dispositivo` | `mps (Apple Silicon GPU)` | Execução acelerada em GPU local com limpeza periódica de cache entre *folds*. |

### Resumo das 5 Famílias MIL Avaliadas

| Família | Referência | Mecanismo Principal |
| :--- | :--- | :--- |
| **ABMIL** | Ilse et al., 2018 | Gated Attention MIL (conjunto não ordenado, atenção por instância). |
| **CLAM-SB** | Lu et al., 2021 | Gated Attention + clustering auxiliar de instâncias top-k positivas/negativas. |
| **DTFD-MIL** | Zhang et al., 2022 | Double-Tier Feature Distillation dividindo a bag em M=4 pseudo-bags. |
| **TransMIL** | Shao et al., 2021 | Transformer com Nyström Attention (O(N)) + PPEG convolucional 2D. |
| **MambaMIL** | Yang et al., 2024 | Sequence-Reordered State-Space MIL (mamba_ssm em CUDA ou SR-SSM vetorizado em MPS/CPU). |

## 2. Compressão e Tempo de Extração por Representação

| Representação | Modo | Instâncias / WSI (Média ± DP) | Redução vs. Baseline | Tempo Médio Extração / WSI |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Grade Fixa 224x224)** | `uniform_grid` | 3051.6 ± 1238.6 | Referência (0%) | 48.31 s |
| **SLIC-500 (centroid_crop)** | `centroid_crop` | 493.2 ± 8.7 | **+83.8%** (6.19×) | 12.41 s |
| **SLIC-500 (masked_bbox)** | `masked_bbox` | 493.2 ± 8.7 | **+83.8%** (6.19×) | 31.43 s |
| **SLIC-1000 (centroid_crop)** | `centroid_crop` | 991.0 ± 9.5 | **+67.5%** (3.08×) | 21.10 s |
| **SLIC-1500 (centroid_crop)** | `centroid_crop` | 1487.8 ± 12.4 | **+51.2%** (2.05×) | 29.52 s |

## 3. Tabela Consolidada 5-Fold Cross-Validation (5 Famílias MIL × 5 Representações)

| Família MIL | Representação | OOF AUC-ROC (36 WSIs) | Fold AUC (Média ± DP) | OOF Bal. Acc | OOF Macro F1 | Inferência (ms/WSI) | Treino/Fold (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ABMIL** | Baseline (Grade Fixa 224x224) | **0.9201** | 0.9622 ± 0.0395 | 0.7500 | 0.7566 | 7.19 ms | 18.3 s |
| **ABMIL** | SLIC-500 (centroid_crop) | **0.9086** | 0.9456 ± 0.0477 | 0.8056 | 0.8024 | 3.18 ms | 11.6 s |
| **ABMIL** | SLIC-500 (masked_bbox) | **0.7824** | 0.7889 ± 0.1335 | 0.5000 | 0.5084 | 3.14 ms | 11.8 s |
| **ABMIL** | SLIC-1000 (centroid_crop) | **0.9074** | 0.9389 ± 0.0324 | 0.7778 | 0.7771 | 4.67 ms | 15.4 s |
| **ABMIL** | SLIC-1500 (centroid_crop) | **0.9213** | 0.9467 ± 0.0518 | 0.7778 | 0.7819 | 6.43 ms | 16.0 s |
| **CLAM-SB** | Baseline (Grade Fixa 224x224) | **0.9282** | 0.9756 ± 0.0247 | 0.8333 | 0.8347 | 6.44 ms | 22.2 s |
| **CLAM-SB** | SLIC-500 (centroid_crop) | **0.9120** | 0.9600 ± 0.0356 | 0.8056 | 0.8095 | 3.12 ms | 14.3 s |
| **CLAM-SB** | SLIC-500 (masked_bbox) | **0.6910** | 0.7667 ± 0.1219 | 0.4722 | 0.4681 | 3.06 ms | 14.6 s |
| **CLAM-SB** | SLIC-1000 (centroid_crop) | **0.9190** | 0.9511 ± 0.0327 | 0.8056 | 0.8071 | 4.70 ms | 19.0 s |
| **CLAM-SB** | SLIC-1500 (centroid_crop) | **0.9016** | 0.9411 ± 0.0329 | 0.7222 | 0.7302 | 5.96 ms | 19.7 s |
| **DTFD-MIL** | Baseline (Grade Fixa 224x224) | **0.9062** | 0.9544 ± 0.0395 | 0.6389 | 0.6275 | 7.28 ms | 25.1 s |
| **DTFD-MIL** | SLIC-500 (centroid_crop) | **0.8970** | 0.9556 ± 0.0427 | 0.7222 | 0.7226 | 4.14 ms | 12.8 s |
| **DTFD-MIL** | SLIC-500 (masked_bbox) | **0.6910** | 0.7778 ± 0.1117 | 0.4444 | 0.4435 | 4.12 ms | 12.8 s |
| **DTFD-MIL** | SLIC-1000 (centroid_crop) | **0.9097** | 0.9578 ± 0.0424 | 0.7222 | 0.7152 | 6.07 ms | 16.6 s |
| **DTFD-MIL** | SLIC-1500 (centroid_crop) | **0.9005** | 0.9600 ± 0.0389 | 0.7222 | 0.7139 | 6.69 ms | 17.1 s |
| **TransMIL** | Baseline (Grade Fixa 224x224) | **0.9421** | 0.9711 ± 0.0395 | 0.7778 | 0.7771 | 34.99 ms | 135.1 s |
| **TransMIL** | SLIC-500 (centroid_crop) | **0.9375** | 0.9733 ± 0.0266 | 0.8333 | 0.8333 | 7.22 ms | 38.8 s |
| **TransMIL** | SLIC-500 (masked_bbox) | **0.6725** | 0.7456 ± 0.0854 | 0.4167 | 0.4140 | 7.20 ms | 38.7 s |
| **TransMIL** | SLIC-1000 (centroid_crop) | **0.9282** | 0.9311 ± 0.0560 | 0.7500 | 0.7468 | 10.04 ms | 51.8 s |
| **TransMIL** | SLIC-1500 (centroid_crop) | **0.8438** | 0.9256 ± 0.0331 | 0.5833 | 0.5885 | 13.80 ms | 76.5 s |
| **MambaMIL** | Baseline (Grade Fixa 224x224) | **0.9213** | 0.9378 ± 0.0975 | 0.7778 | 0.7786 | 62.89 ms | 198.1 s |
| **MambaMIL** | SLIC-500 (centroid_crop) | **0.8565** | 0.9333 ± 0.0843 | 0.6667 | 0.6673 | 13.29 ms | 46.4 s |
| **MambaMIL** | SLIC-500 (masked_bbox) | **0.7280** | 0.7667 ± 0.1654 | 0.5278 | 0.5299 | 13.30 ms | 46.4 s |
| **MambaMIL** | SLIC-1000 (centroid_crop) | **0.8796** | 0.9367 ± 0.0875 | 0.7222 | 0.7254 | 22.85 ms | 75.0 s |
| **MambaMIL** | SLIC-1500 (centroid_crop) | **0.9155** | 0.9300 ± 0.0836 | 0.6944 | 0.6943 | 29.73 ms | 105.9 s |

## 4. Melhor Representação por Família MIL (por OOF AUC-ROC)

| Família MIL | Melhor Representação | OOF AUC-ROC | OOF Bal. Acc | Redução de Instâncias |
| :--- | :--- | :---: | :---: | :---: |
| **ABMIL** | SLIC-1500 (centroid_crop) | **0.9213** | 0.7778 | +51.2% |
| **CLAM-SB** | Baseline (Grade Fixa 224x224) | **0.9282** | 0.8333 | +0.0% |
| **DTFD-MIL** | SLIC-1000 (centroid_crop) | **0.9097** | 0.7222 | +67.5% |
| **TransMIL** | Baseline (Grade Fixa 224x224) | **0.9421** | 0.7778 | +0.0% |
| **MambaMIL** | Baseline (Grade Fixa 224x224) | **0.9213** | 0.7778 | +0.0% |

## 5. Gráficos e Dados Exportados
- **Dados tabulares:** `benchmark_results.csv`
- **Curva Pareto (AUC vs. Instâncias):** `pareto_auc_vs_instances.png`
- **Matriz Comparativa (Heatmap):** `heatmap_matrix_auc.png`

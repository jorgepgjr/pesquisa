# Relatório Comparativo — TCGA-RCC: Grade Fixa (Baseline) vs. SLIC Superpixels em Gated ABMIL

## 1. Configuração Experimental e Parâmetros Utilizados

| Categoria | Parâmetro | Valor Utilizado | Explicação Simples |
| :--- | :--- | :---: | :--- |
| **Dataset** | `CLASSES` | `KIRC, KIRP, KICH` | Os 3 subtipos de carcinoma renal do TCGA-RCC (`KIRC` = células claras, `KIRP` = papilar, `KICH` = cromófobo). |
| **Dataset** | `SAMPLES_PER_CLASS` | `12` (total: `36`) | Quantidade de lâminas baixadas por classe, garantindo estritamente 1 lâmina por paciente. |
| **Dataset** | `Splits (train / val / test)` | `24 / 6 / 6` (`70%/15%/15%`) | Divisão estratificada por classe e agrupada por `patient_id` (zero vazamento de pacientes entre splits). |
| **Dataset** | `MIN / MAX_FILE_SIZE` | `80 MB – 900 MB` | Faixa de tamanho usada na API do GDC (ordenada do menor para o maior) para manter o piloto viável. |
| **Reprodutibilidade** | `SEED` | `42` | Semente fixa aplicada em Python, NumPy e PyTorch para resultados reprodutíveis em ambos os pipelines. |
| **WSI & Baseline** | `TARGET_MAGNIFICATION` | `20x` | Nível de zoom em que os recortes celulares são extraídos da WSI para alimentar a rede neural. |
| **WSI & Baseline** | `PATCH_SIZE` | `224×224` px | Dimensão quadrada de entrada de cada patch enviado à ResNet-50 (tanto no Baseline quanto no SLIC). |
| **WSI & Baseline** | `TISSUE_THRESHOLD` | `50%` | Fração mínima de tecido na máscara HSV/Otsu para um patch da grade fixa ser mantido (descarta fundo branco). |
| **WSI & Baseline** | `BACKGROUND_COLOR` | `RGB (235, 235, 235)` | Cor cinza-claro de fundo usada para preencher bordas (padding) ou pixels externos ao polígono no `masked_bbox`. |
| **SLIC** | `SLIC_MAGNIFICATION` | `1.25x` | Baixa resolução usada para segmentar os superpixels sem estourar memória RAM, antes de projetar para `20x`. |
| **SLIC** | `SLIC_N_SEGMENTS` | `500` | Número alvo aproximado de superpixels espalhados dentro da máscara de tecido da lâmina. |
| **SLIC** | `SLIC_COMPACTNESS` | `10` | Equilíbrio entre regularidade espacial (mais alto = formas mais quadradas) e aderência às bordas de cor (mais baixo = mais orgânico). |
| **SLIC** | `SLIC_MIN_AREA_RATIO` | `15%` | Descarta fragmentos residuais cuja área seja menor que 15% da área mediana dos superpixels da lâmina. |
| **SLIC** | `EXTRACTION_MODE` | `centroid_crop` | Estratégia para converter o superpixel em `224×224`: `centroid_crop` recorta ao redor do centroide em `20x`; `masked_bbox` mascara a bounding box e redimensiona. |
| **Feature Extractor** | `Backbone` | `ResNet-50 (ImageNet, layer3)` | Rede pré-treinada congelada (`.eval()`, sem gradientes), truncada no 3º bloco residual + pooling global. |
| **Feature Extractor** | `FEATURE_DIM` | `1024` | Tamanho do vetor numérico (embedding) gerado para cada patch ou superpixel. |
| **Hardware** | `DEVICE / BATCH / WORKERS` | `mps (Apple Silicon GPU)` / `64` / `8` | Dispositivo detectado automaticamente, tamanho de lote na extração e threads paralelas de leitura no OpenSlide. |
| **ABMIL** | `MIL_HIDDEN_DIM` | `512` | Dimensão da camada linear de projeção (`1024 → 512` + `ReLU`) que comprime os embeddings antes da atenção. |
| **ABMIL** | `MIL_ATTN_DIM` | `256` | Dimensão interna dos ramos de *Gated Attention* ($V$ `tanh` e $U$ `sigmoid`, `512 → 256 → 1`). |
| **ABMIL** | `MIL_DROPOUT` | `0.25` | Taxa de *dropout* (25%) aplicada após a projeção para reduzir *overfitting* em coortes pequenas. |
| **ABMIL** | `MIL_EPOCHS` | `40` | Quantidade total de épocas de treinamento sobre o conjunto `train` (melhor checkpoint salvo por maior `val` AUC-ROC). |
| **ABMIL** | `Otimizador / LR / WD` | `AdamW` / `2e-04` / `1e-04` | Algoritmo de atualização de pesos, taxa de aprendizado (*learning rate*) e regularização L2 (*weight decay*). |
| **ABMIL** | `Função de Perda` | `CrossEntropyLoss (balanceada)` | Entropia cruzada multiclasse ponderada inversamente pela frequência de cada classe no conjunto de treino. |

## 2. Tabela Comparativa Final (Conjunto de Teste)

| Métrica | Baseline (Grade Fixa 224x224) | Proposta (SLIC Superpixels) | Diferença (SLIC vs. Baseline) |
| :--- | :---: | :---: | :---: |
| **AUC-ROC (Macro OvR)** | 0.8333 | 0.7917 | -0.0417 |
| **Balanced Accuracy** | 0.8333 | 0.6667 | -0.1667 |
| **Macro F1-Score** | 0.8222 | 0.6556 | -0.1667 |
| **Val AUC-ROC (Melhor Época)** | 1.0000 (ep. 39) | 1.0000 (ep. 39) | +0.0000 |
| **Média de Instâncias / WSI** | 3051.6 ± 1238.6 | 493.2 ± 8.7 | **+83.8% redução** (6.19x) |
| **Tempo Médio de Extração / WSI (s)** | 48.31 s | 12.41 s | -35.90 s |
| **Tempo Médio de Inferência ABMIL / WSI (ms)** | 6.81 ms | 2.85 ms | 2.39x |

## 3. Análise da Taxa de Compressão de Instâncias
- O pipeline **Baseline (Grade Fixa)** gerou em média **3051.6** patches por WSI.
- O pipeline **SLIC Superpixels** gerou em média **493.2** superpixels por WSI.
- Isso representa uma redução média de **83.8%** no tamanho das *bags* (fator de compressão de **6.19x**), impactando diretamente o custo de memória e o tempo de agregação no ABMIL.

## 4. Predições Individuais no Conjunto de Teste

| Slide ID | Paciente | Real | Pred Baseline | Pred SLIC | N Baseline | M SLIC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TCGA-A3-3357-01Z-00-DX1.b85a8293-7b4f-4a8a-b799-77d7d7b39b3e` | `TCGA-A3-3357` | KIRC | KIRC | KIRC | 2956 | 493 |
| `TCGA-A3-3323-01Z-00-DX1.8225cfd4-6b2c-48b8-bd78-fd574557b4e8` | `TCGA-A3-3323` | KIRC | KIRC | KIRC | 2931 | 500 |
| `TCGA-A4-A5DU-01Z-00-DX1.ACCD40B6-CC28-4E89-B9A9-9199F0541075` | `TCGA-A4-A5DU` | KIRP | KIRP | KIRP | 2105 | 497 |
| `TCGA-B3-8121-01Z-00-DX1.1F484841-E8CA-4783-B75A-7923A11D5BDA` | `TCGA-B3-8121` | KIRP | KIRP | KICH | 1521 | 495 |
| `TCGA-NP-A5H7-01Z-00-DX1.3AEF89FD-4E13-433C-85D8-C8F9F9EA9EF3` | `TCGA-NP-A5H7` | KICH | KICH | KICH | 3217 | 497 |
| `TCGA-KN-8432-01Z-00-DX1.D4136A31-C2DC-432C-96FB-FD5EE47ECC0D` | `TCGA-KN-8432` | KICH | KIRC | KIRC | 3489 | 500 |

## 5. Artefatos Visuais Gerados
- **Sobreposições SLIC (`outputs/visual_slic/`):** 6 arquivo(s)
- **Mapas de Atenção Comparativos (`outputs/heatmaps/`):** 6 arquivo(s)

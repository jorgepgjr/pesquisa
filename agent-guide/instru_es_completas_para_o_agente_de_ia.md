# Missão: Pipeline Experimental Ponta a Ponta — Classificação de WSI Renal (TCGA-RCC) com SLIC Superpixels vs. Grade Fixa em MIL

Você atuará como um Engenheiro de Pesquisa em Patologia Computacional. Sua tarefa é implementar, validar e executar um experimento completo e reprodutível em Python (agnóstico a hardware específico, adaptando-se dinamicamente à GPU/CPU e memória disponíveis no servidor Linux) demonstrando a diferença entre:
1. **Baseline (Grade Fixa / Uniform Tiling):** Fatiamento tradicional da WSI em patches quadrados fixos (`224x224` em `20x`).
2. **Proposta (SLIC Piramidal):** Segmentação da WSI em baixa resolução usando SLIC Superpixels, projeção para `20x` e extração de embeddings (suportando dois modos configuráveis: `centroid_crop` e `masked_bbox`).

Ambas as abordagens alimentarão o mesmo modelo **ABMIL (Gated Attention MIL)** para classificação multiclasse do **TCGA-RCC** (`KIRC`, `KIRP`, `KICH`).

---

## Regras Estritas de Execução e Validação
1. **Gerenciamento de Ambiente:** Utilize exclusivamente o **`uv`** (`uv init`, `uv add`, `uv run`) para gerenciar o projeto e o ambiente virtual. Nunca use `pip` global.
2. **Agnosticismo de Hardware:** O código não deve conter caminhos fixos de usuários ou nomes de máquinas. Detecte automaticamente GPU CUDA (com fallback seguro para CPU), número de núcleos de CPU disponíveis (`os.cpu_count()`) e ajuste o `batch_size` e `num_workers` de forma segura.
3. **Execução Incremental:** Execute **uma fase por vez**. Ao final de cada fase, rode o **Checkpoint de Validação** correspondente. **NÃO avance para a próxima fase** se algum teste falhar ou gerar valores inválidos (`NaN`, tensores vazios, imagens corrompidas ou *data leakage* de pacientes).
4. **Integridade Científica:** Garanta que o mesmo paciente (`patient_id`) nunca apareça em mais de um split (`train`, `val`, `test`) e que ambos os pipelines (Baseline e SLIC) utilizem rigorosamente os mesmos splits e a mesma semente aleatória (`seed = 42`).

---

## Estrutura de Diretórios Esperada
Crie o projeto dentro de `experimento_slic_mil/` (relativo ao diretório de trabalho atual) com a seguinte organização:
```text
experimento_slic_mil/
├── pyproject.toml
├── config.py
├── feature_extractor.py
├── 01_download_tcga.py
├── 02_extract_baseline_grid.py
├── 03_extract_slic_superpixels.py
├── 04_train_eval_mil.py
├── 05_generate_report_visuals.py
├── data/
│   ├── raw_wsi/              # Arquivos .svs baixados do GDC
│   ├── splits.csv            # Mapeamento slide_id, patient_id, label, split
│   ├── features_baseline/    # Tensores .pt [N_patches, 1024] + coords
│   └── features_slic/        # Tensores .pt [N_superpixels, 1024] + coords/polígonos
└── outputs/
    ├── visual_slic/          # Sobreposições dos superpixels nas WSIs
    ├── heatmaps/             # Mapas de calor de atenção (Baseline vs SLIC)
    └── results_summary.md    # Tabela comparativa final
```

---

## FASE 1: Configuração do Ambiente (`uv`) e `config.py`

### Tarefas:
1. Verifique se `uv` e `libopenslide0` (dependência de sistema do `openslide-python`) estão disponíveis no sistema. Caso `uv` não esteja no `PATH`, instale-o localmente ou localize-o.
2. Inicialize o projeto com `uv init` e adicione as dependências:
   `torch`, `torchvision`, `openslide-python`, `scikit-image`, `scikit-learn`, `opencv-python-headless`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `requests`, `pydantic`.
3. Crie o arquivo `config.py` usando caminhos relativos (`pathlib.Path(__file__).parent`) e centralizando todos os parâmetros:
   - `SEED = 42`
   - `CLASSES = ["KIRC", "KIRP", "KICH"]`
   - `SAMPLES_PER_CLASS = 12` (Total: 36 lâminas, 1 lâmina por paciente)
   - `TARGET_MAGNIFICATION = 20.0` (nível de extração das features)
   - `SLIC_MAGNIFICATION = 1.25` (nível de baixa resolução para rodar o SLIC)
   - `PATCH_SIZE = 224`
   - `SLIC_N_SEGMENTS = 500` (número alvo aproximado de superpixels na área da imagem antes do filtro de tecido)
   - `SLIC_COMPACTNESS = 10.0`
   - `EXTRACTION_MODE = "centroid_crop"` (deve aceitar `"centroid_crop"` ou `"masked_bbox"`)
   - `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`
   - `BATCH_SIZE = 64` (ajustável conforme VRAM disponível)
   - `NUM_WORKERS = min(8, os.cpu_count() or 2)`

### Checkpoint de Validação 1:
Execute um comando via `uv run python -c ...` que importe `torch`, `openslide`, `skimage.segmentation.slic`, `cv2`, `sklearn` e `config`, exibindo o dispositivo computacional detectado (`cuda` + nome da GPU, ou `cpu`) e o número de workers configurados.

---

## FASE 2: Download Automatizado do Subconjunto TCGA-RCC (`01_download_tcga.py`)

### Tarefas:
1. Implemente `01_download_tcga.py` consultando a API REST oficial do GDC (`https://api.gdc.cancer.gov/files`).
2. Filtre por:
   - `cases.project.project_id` em `["TCGA-KIRC", "TCGA-KIRP", "TCGA-KICH"]`
   - `data_type`: `"Slide Image"`
   - `experimental_strategy`: `"Diagnostic Slide"` (lâminas FFPE H&E diagnósticas)
   - `data_format`: `"SVS"`
   - `access`: `"open"`
3. Para manter o download rápido e viável em qualquer servidor, ordene por `file_size` crescente e selecione **apenas 1 lâmina por `cases.submitter_id` (`patient_id`)**, filtrando lâminas que possuam metadado de magnificação compatível com `20x` ou `40x` e tamanho razoável (ex.: entre 80 MB e 900 MB), até completar `SAMPLES_PER_CLASS` (12 lâminas) por classe.
4. Baixe os arquivos `.svs` para `data/raw_wsi/` usando streaming com barra de progresso (`tqdm`) e verifique o `md5sum` de cada arquivo após o download.
5. Gere `data/splits.csv` contendo `slide_id`, `patient_id`, `filename`, `label`, `label_idx` e `split` (`train`: 70%, `val`: 15%, `test`: 15%), usando divisão estratificada por classe e agrupada por `patient_id`.

### Checkpoint de Validação 2:
Escreva e rode um script de verificação que confirme:
- Todas as 36 lâminas existem em `data/raw_wsi/` e abrem sem erro via `openslide.OpenSlide()`.
- Nenhuma lâmina está corrompida e todas têm propriedades de resolução/magnificação legíveis.
- Em `data/splits.csv`, a interseção de `patient_id` entre `train`, `val` e `test` é rigorosamente vazia (`set_train & set_val == set()`, etc.) e todas as 3 classes estão presentes nos 3 splits.

---

## FASE 3: Pipeline Baseline — Grade Fixa (`02_extract_baseline_grid.py`)

### Tarefas:
1. Implemente um módulo compartilhado `feature_extractor.py` que carregue uma **ResNet-50** (`torchvision.models.resnet50(weights="DEFAULT")`) truncada após o `layer3` + `AdaptiveAvgPool2d((1, 1))`, produzindo vetores de **1024 dimensões** em modo `.eval()` sem gradientes (`torch.no_grad()`), com normalização padrão ImageNet.
2. Em `02_extract_baseline_grid.py`:
   - Para cada WSI em `data/splits.csv`, gere uma máscara binária de tecido em baixa resolução usando conversão para espaço HSV (canal Saturação + limiarização de Otsu + fechamento morfológico) para descartar o fundo branco.
   - Percorra a lâmina em `20x` com uma grade uniforme sem sobreposição de passos `224x224` pixels.
   - Mantenha apenas patches cujo percentual de tecido na máscara seja $\ge 50\%$.
   - Extraia os embeddings em *batches* no dispositivo configurado e salve em `data/features_baseline/{slide_id}.pt` um dicionário contendo:
     `{"features": Tensor[N, 1024], "coords": Tensor[N, 2], "patch_size": 224, "extraction_time_sec": float}`.

### Checkpoint de Validação 3:
Verifique todos os 36 arquivos em `data/features_baseline/*.pt`:
- Nenhum arquivo pode ter `N == 0` instâncias.
- Nenhum tensor pode conter `NaN` ou `Inf`.
- Imprima a média e desvio padrão do número de patches por lâmina no Baseline.

---

## FASE 4: Pipeline Proposto — SLIC Superpixels (`03_extract_slic_superpixels.py`)

### Tarefas:
1. Implemente `03_extract_slic_superpixels.py` utilizando exatamente a **mesma máscara de tecido** e o **mesmo `feature_extractor.py` (ResNet-50 1024-d)** da Fase 3.
2. Para cada WSI:
   - Extraia a imagem RGB no nível mais próximo de `SLIC_MAGNIFICATION` ($1.25\text{x}$).
   - Execute `skimage.segmentation.slic(..., n_segments=SLIC_N_SEGMENTS, compactness=SLIC_COMPACTNESS, mask=tissue_mask, start_label=1, convert2lab=True)`.
   - Para cada superpixel válido (descartando rótulo `0` de fundo e regiões minúsculas com área < 15% da área mediana dos superpixels):
     - Calcule o centroide $(c_x, c_y)$ e a *bounding box* no nível baixo e converta as coordenadas para a escala de `20x` (multiplicando pelo fator de escala `downsample_low / downsample_20x`).
     - Implemente a bifurcação controlada por `config.EXTRACTION_MODE`:
       - **Se `"centroid_crop"`:** Leia um recorte `224x224` em `20x` centrado em $(c_x, c_y)$ (aplicando padding com cor média de fundo se encostar na borda da WSI).
       - **Se `"masked_bbox"`:** Leia a *bounding box* do superpixel em `20x`, aplique a máscara poligonal rasterizada do superpixel zerando/preenchendo pixels externos com a cor média de fundo `(235, 235, 235)` e redimensione para `224x224`.
   - Extraia os embeddings e salve em `data/features_slic/{slide_id}.pt` contendo:
     `{"features": Tensor[M, 1024], "coords": Tensor[M, 2], "labels_map": ndarray, "mode": config.EXTRACTION_MODE, "extraction_time_sec": float}`.
3. Para as 6 primeiras lâminas (2 de cada classe), salve em `outputs/visual_slic/{slide_id}_slic.png` uma imagem lado a lado mostrando: (a) Thumbnail original da WSI e (b) Contornos dos superpixels SLIC desenhados sobre o tecido (`mark_boundaries`).

### Checkpoint de Validação 4:
Verifique todos os 36 arquivos em `data/features_slic/*.pt`:
- Confirme que `M > 0`, `features.shape == (M, 1024)` e zero valores `NaN`/`Inf`.
- Confirme que as 6 imagens em `outputs/visual_slic/` foram geradas com tamanho $> 50\text{ KB}$.
- Imprima o comparativo de compressão de instâncias: **Média de patches no Baseline vs. Média de superpixels no SLIC** (percentual de redução de instâncias por lâmina).

---

## FASE 5: Treinamento ABMIL, Avaliação Comparativa e Mapas de Atenção (`04_train_eval_mil.py` e `05_generate_report_visuals.py`)

### Tarefas:
1. Implemente `04_train_eval_mil.py` aceitando o argumento CLI `--experiment` (`baseline` ou `slic`).
2. Construa o modelo **Gated ABMIL** (Ilse et al., 2018):
   - Projeção linear `1024 -> 512` + `ReLU` + `Dropout(0.25)`
   - Atenção com gate: $V \in \mathbb{R}^{512 \times 256}$ (`tanh`), $U \in \mathbb{R}^{512 \times 256}$ (`sigmoid`), $w \in \mathbb{R}^{256 \times 1}$, seguida de `Softmax` sobre as $N$ instâncias da *bag*.
   - Classificador final `512 -> 3` classes (`KIRC`, `KIRP`, `KICH`).
3. Treine por `40` épocas usando `AdamW` (`lr=2e-4`, `weight_decay=1e-4`), `CrossEntropyLoss` com pesos balanceados por classe, e salve o melhor checkpoint baseado na **AUC-ROC macro** no conjunto de validação (`val`).
4. Avalie o melhor checkpoint no conjunto de teste (`test`) calculando:
   - **AUC-ROC (Macro OvR)**
   - **Balanced Accuracy**
   - **Macro F1-Score**
   - **Média de instâncias por WSI**
   - **Tempo médio de inferência por lâmina (ms)**
5. Execute `04_train_eval_mil.py` para ambos os experimentos (`--experiment baseline` e `--experiment slic`).
6. Crie `05_generate_report_visuals.py` para:
   - Consolidar todas as métricas em `outputs/results_summary.md` (incluindo tabela comparativa direta Baseline vs. SLIC e análise da taxa de compressão).
   - Gerar em `outputs/heatmaps/` figuras comparativas lado a lado (WSI Original | Mapa de Atenção ABMIL Baseline | Mapa de Atenção ABMIL SLIC) para as lâminas do conjunto de teste, normalizando os escores de atenção $\alpha_i$ por percentil para visualização clara.

### Checkpoint Final (Conclusão):
Apresente no terminal:
1. A tabela comparativa final lida de `outputs/results_summary.md`.
2. A lista de todos os arquivos gerados em `outputs/visual_slic/` e `outputs/heatmaps/`.
3. Uma verificação confirmando que não houve erros de execução em nenhuma etapa.
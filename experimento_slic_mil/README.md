# Experimento SLIC Superpixels vs. Grade Fixa em MIL (TCGA-RCC)

Pipeline experimental ponta a ponta, reprodutível e agnóstico a hardware para classificação multiclasse de *Whole Slide Images* (WSI) renais (**TCGA-RCC**: `KIRC`, `KIRP`, `KICH`), comparando diretamente:

1. **Baseline (Grade Fixa / Uniform Tiling):** fatiamento tradicional em patches quadrados `224x224` em `20x` sem sobreposição, mantendo apenas patches com $\ge 50\%$ de tecido.
2. **Proposta (SLIC Piramidal):** segmentação de tecido em baixa resolução (`1.25x`) usando a mesma máscara HSV/Otsu, agrupamento em superpixels SLIC, projeção das regiões válidas para `20x` (modos configuráveis `centroid_crop` ou `masked_bbox`) e extração com o mesmo extrator ResNet-50 (`1024-d`).

Ambas as abordagens alimentam exatamente o mesmo agregador **Gated ABMIL** (Ilse et al., 2018) sobre os mesmos *splits* estratificados por classe e agrupados por paciente (`SEED = 42`, zero *data leakage*).

---

## Estrutura do Projeto

| Arquivo / Pasta | Função |
| :--- | :--- |
| `pyproject.toml` | Projeto gerenciado via `uv` com todas as 12 dependências especificadas (sem caminhos ou dados pessoais fixos) |
| `config.py` | Parâmetros centralizados (`SEED=42`, classes, `20x`/`1.25x`, SLIC, modos `centroid_crop`/`masked_bbox`), caminhos relativos e detecção automática de CUDA/CPU, VRAM (`BATCH_SIZE`) e `NUM_WORKERS` |
| `feature_extractor.py` | ResNet-50 pré-treinada truncada após `layer3` + `AdaptiveAvgPool2d((1, 1))` (`1024-d`, normalização ImageNet, `.eval()`, `torch.no_grad()`), máscara de tecido HSV (Saturação + Otsu + fechamento morfológico) compartilhada e leitura segura de regiões em `20x` com padding `(235, 235, 235)` |
| `01_download_tcga.py` | Consulta à API REST oficial do GDC (`TCGA-KIRC`, `TCGA-KIRP`, `TCGA-KICH`, `Diagnostic Slide`, `SVS`, `open`, `80–900 MB`, 1 lâmina por paciente ordenada por tamanho), download em streaming com `tqdm` + verificação `md5sum` e OpenSlide (`20x`/`40x`), e geração de `data/splits.csv` estratificado sem vazamento de pacientes (suporta `--dry-run`) |
| `02_extract_baseline_grid.py` | **Fase 3** — Grade fixa `224x224` em `20x` sem sobreposição ($\ge 50\%$ tecido) salvando `data/features_baseline/{slide_id}.pt` |
| `03_extract_slic_superpixels.py` | **Fase 4** — SLIC piramidal em `1.25x` sobre a mesma máscara de tecido, filtro de área `< 15%` da mediana, projeção para `20x`, modos `centroid_crop` e `masked_bbox`, salvamento em `data/features_slic/{slide_id}.pt` e 6 figuras em `outputs/visual_slic/` (2 por classe) |
| `04_train_eval_mil.py` | **Fase 5a** — Gated ABMIL (Ilse et al., 2018), `--experiment baseline\|slic`, 40 épocas (`AdamW`, `lr=2e-4`, `weight_decay=1e-4`, `CrossEntropyLoss` com pesos balanceados), melhor checkpoint pela AUC-ROC macro em `val` e avaliação completa em `test` |
| `05_generate_report_visuals.py` | **Fase 5b** — Consolidação de métricas e taxa de compressão em `outputs/results_summary.md` e geração dos mapas de atenção comparativos lado a lado (normalizados por percentil) em `outputs/heatmaps/` |
| `validate_checkpoints.py` | Script automatizado para validar os Checkpoints 1 a 5 entre cada fase |
| `data/` | Diretórios para `raw_wsi/`, `splits.csv`, `features_baseline/` e `features_slic/` |
| `outputs/` | Diretórios para `visual_slic/`, `heatmaps/`, `checkpoints/` e `results_summary.md` |

---

## Pré-requisitos de Sistema

- **`uv`** instalado no `PATH` ([https://docs.astral.sh/uv/](https://docs.astral.sh/uv/))
- **OpenSlide** (biblioteca nativa exigida pelo `openslide-python`):
  - **Ubuntu / Debian:**
    ```bash
    sudo apt-get update && sudo apt-get install -y libopenslide0
    ```
  - **macOS (Homebrew):**
    ```bash
    brew install openslide
    ```

---

## Como Rodar no Servidor Linux (Fase a Fase com Checkpoints)

Execute incrementalmente uma fase por vez dentro de `experimento_slic_mil/`, validando o checkpoint correspondente antes de avançar:

```bash
cd experimento_slic_mil

# Fase 1 — Sincronizar ambiente virtual via uv e validar Checkpoint 1
uv sync
uv run python validate_checkpoints.py --phase 1

# Fase 2 — Download do subconjunto TCGA-RCC (36 lâminas, 12/classe, 1/paciente) + splits.csv
# (Opcional: rode primeiro com --dry-run para listar os candidatos da API do GDC sem baixar)
uv run python 01_download_tcga.py --dry-run
uv run python 01_download_tcga.py
uv run python validate_checkpoints.py --phase 2

# Fase 3 — Extração Baseline (Grade Fixa 224x224 @ 20x) + Checkpoint 3
uv run python 02_extract_baseline_grid.py
uv run python validate_checkpoints.py --phase 3

# Fase 4 — Extração SLIC Superpixels (escolha --mode centroid_crop ou --mode masked_bbox) + Checkpoint 4
uv run python 03_extract_slic_superpixels.py --mode centroid_crop
# Alternativa para estudo de ablação:
# uv run python 03_extract_slic_superpixels.py --mode masked_bbox --overwrite
uv run python validate_checkpoints.py --phase 4

# Fase 5 — Treinamento/Avaliação ABMIL + Relatório Final + Mapas de Atenção + Checkpoint Final
uv run python 04_train_eval_mil.py --experiment baseline
uv run python 04_train_eval_mil.py --experiment slic
uv run python 05_generate_report_visuals.py
uv run python validate_checkpoints.py --phase 5
```

---

## Variáveis de Ambiente Opcionais

| Variável | Descrição | Padrão |
| :--- | :--- | :--- |
| `SLIC_EXTRACTION_MODE` | Estratégia de extração SLIC (`centroid_crop` ou `masked_bbox`) | `centroid_crop` |
| `SLIC_MIL_BATCH_SIZE` | Sobrescreve o *batch size* detectado dinamicamente pela VRAM | Dinâmico (32 / 64 / 128) |
| `SLIC_MIL_NUM_WORKERS` | Sobrescreve o número de *workers* detectado pela CPU | `min(8, os.cpu_count())` |

---

## Notas Técnicas e Validação Prévia

- **Validação prévia realizada antes da execução em servidor:**
  - **Checkpoint 1:** imports (`torch`, `openslide`, `skimage.segmentation.slic`, `cv2`, `sklearn`, `config`) e detecção de hardware validados via `uv run`.
  - **Integridade científica dos splits:** função `create_stratified_grouped_splits` validada para 36 lâminas (12/classe -> `24 train / 6 val / 6 test`, interseção de `patient_id` estritamente vazia e todas as 3 classes em todos os splits).
  - **Extrator ResNet-50 (`1024-d`) e Pipeline Baseline (Fase 3):** validados em lâminas piramidais sintéticas temporárias (diretórios `data/` e `outputs/` mantidos limpos).
- **Observação sobre macOS arm64 vs. Servidor Linux:**
  - Em testes locais no macOS arm64 (CPU), a chamada `skimage.color.rgb2xyz` dentro de `slic(..., convert2lab=True)` apresentou segfault intermitente ligado ao Apple Accelerate BLAS (NumPy + PyTorch CPU). No servidor alvo **Ubuntu Linux x86_64 + GPU CUDA** (OpenBLAS/MKL), esse conflito específico do Apple Accelerate não ocorre.
  - A leitura paralela de patches utiliza `ThreadPoolExecutor` sobre o handle do `OpenSlide` (evitando conflitos conhecidos de `fork()` com `libopenslide`/GLib em `DataLoader` multiprocesso no Linux).

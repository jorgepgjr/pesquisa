# Registro de Decisões Metodológicas — Experimento Piloto (SLIC + MIL em WSI Renal)

## 1. Objetivo do Experimento
Demonstrar de forma empírica, visual e quantitativa o potencial do pré-processamento baseado em superpixels (SLIC) aplicado a *Whole Slide Images* (WSI) na classificação via *Multiple Instance Learning* (MIL), comparando-o diretamente contra a abordagem padrão da literatura (grade uniforme fixa / *tiling*).

## 2. Dataset Escolhido: Subconjunto Estratificado do TCGA-RCC
* **Decisão:** Utilizar um mini-cohort balanceado do **TCGA-RCC** (*Renal Cell Carcinoma*), contemplando os três subtipos principais: **KIRC** (*Clear Cell*), **KIRP** (*Papillary*) e **KICH** (*Chromophobe*), com download automatizado via API pública do GDC (*Genomic Data Commons*).
* **Por que tomamos essa decisão:**
  1. **Alinhamento com a tarefa principal:** Diferente de datasets focados exclusivamente em segmentação de estruturas (como o HuBMAP), o TCGA-RCC é o benchmark padrão-ouro da literatura de Patologia Computacional (CLAM, TransMIL, DTFD-MIL) para **classificação a nível de lâmina inteira (WSI)**.
  2. **Viabilidade computacional e de armazenamento:** Baixar um subconjunto estratificado (ex.: 12 a 15 lâminas por classe = 36 a 45 WSIs no total) permite executar todo o pipeline em poucas horas sem consumir terabytes de disco.
  3. **Rigor metodológico (Zero Data Leakage):** A seleção garante estritamente **1 lâmina por paciente (`patient_id`)**, impedindo que lâminas do mesmo indivíduo caiam simultaneamente nos conjuntos de treino, validação e teste.

## 3. Estratégia de Escala do SLIC: Abordagem Piramidal (Baixa $\rightarrow$ Alta Resolução)
* **Decisão:** Executar a segmentação de tecido (limiarização de Otsu no espaço HSV) e o algoritmo **SLIC** no nível de baixa magnificação da pirâmide da WSI (equivalente a $\approx 1.25\text{x}$ ou $2.5\text{x}$), projetando em seguida as coordenadas e polígonos de cada superpixel para o nível de alta magnificação ($20\text{x}$) para extração de características.
* **Por que tomamos essa decisão:**
  1. **Eficiência de memória e tempo:** Rodar SLIC diretamente na resolução nativa ($20\text{x}$ ou $40\text{x}$, que ultrapassa $50.000 \times 50.000$ pixels) causaria estouro de RAM e tempo proibitivo de CPU.
  2. **Coerência morfológica:** Em baixa magnificação, o SLIC agrupa macro-regiões teciduais homogêneas (estroma, arquitetura papilar, ninhos de células claras, necrose), reduzindo a redundância espacial antes da extração fina em $20\text{x}$.

## 4. Representação das Instâncias do Superpixel: Modo Duplo Configurável
* **Decisão:** Implementar ambas as estratégias de conversão de superpixel (polígono irregular) para entrada da rede extratora ($224 \times 224$ pixels) controladas por uma variável explícita no arquivo de configuração (`EXTRACTION_MODE`):
  * `"centroid_crop"`: Recorte quadrado $224 \times 224$ em $20\text{x}$ centrado no centroide $(c_x, c_y)$ do superpixel.
  * `"masked_bbox"`: Recorte da *bounding box* do superpixel em $20\text{x}$ com mascaramento dos pixels externos ao polígono (preenchidos com a cor média de fundo) e redimensionamento para $224 \times 224$.
* **Por que tomamos essa decisão:**
  1. **Estudo de ablação embutido:** Permite avaliar se o modelo MIL se beneficia mais do **contexto de vizinhança** (`centroid_crop`) ou do **isolamento morfológico estrito** da região segmentada (`masked_bbox`), sem precisar reescrever o pipeline.

## 5. Arquitetura Modular: Baseline vs. SLIC em Scripts Independentes
* **Decisão:** Separar a extração de características em dois scripts independentes (`02_extract_baseline_grid.py` e `03_extract_slic_superpixels.py`) que produzem exatamente o mesmo formato de saída (tensores `.pt` de dimensão $[N_{\text{instâncias}}, D]$), alimentando o mesmo script de treino/avaliação (`04_train_eval_mil.py`).
* **Por que tomamos essa decisão:**
  1. **Comparação justa (Teste A/B controlado):** Garante que o extrator de *features* (ResNet-50), os *splits* de pacientes, a arquitetura do agregador (ABMIL), a função de perda e os hiperparâmetros de treinamento sejam **100% idênticos**, isolando exclusivamente o efeito da representação espacial (Grade Fixa vs. Superpixels SLIC).
  2. **Clareza didática e reprodutibilidade:** Facilita a inspeção de código e a reprodução isolada de cada abordagem.

## 6. Stack Tecnológica e Infraestrutura
* **Gerenciador de pacotes:** `uv` (criação ultrarrápida de ambiente virtual isolado e resolução determinística de dependências via `pyproject.toml`).
* **Extrator de Features:** ResNet-50 pré-treinada (truncada no terceiro bloco residual, gerando embeddings de 1024 dimensões — padrão clássico do CLAM/ABMIL para prototipagem rápida).
* **Agregador MIL:** Attention-Based MIL (**ABMIL** — Ilse et al., 2018) com mecanismo de *Gated Attention*, por ser leve, interpretável (gera pesos de atenção $\alpha_i$ diretos por instância para mapas de calor) e rápido para treinar.
* **Ambiente alvo:** Servidor Ubuntu Linux (`FREYA` — RTX 4090 24GB VRAM, 62GB RAM, Ryzen 9 7900X3D).
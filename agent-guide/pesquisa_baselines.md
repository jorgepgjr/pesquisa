# Extratores (FMs), Agregadores MIL e Métricas

## 1. Foundation Models Selecionados (ViT Congelados)
Todos treinados exclusivamente em coortes hospitalares privadas (zero *data leakage* com TCGA/datasets públicos):

| Extrator | Arquitetura / Parâmetros | Dimensão ($D$) | Magnificação (MPP) | Papel no Experimento |
| :--- | :--- | :---: | :--- | :--- |
| **UNI** | `ViT-L/16` (307M) | **1024** (`[CLS]`) | Fixo **20x** ($0.50\text{ MPP}$) | Âncora comparativa da literatura sob escala rígida. |
| **UNI2-h** | `ViT-H/14` c/ 8 registers (681M) | **1536** (`[CLS]`) | Multi-escala (**~9x–25x**) | Evolução geracional do UNI com flexibilidade de zoom. |
| **Virchow2** | `ViT-H/14` c/ 4 registers (632M) | **1280** ou **2560** (`[CLS] \|\| mean_patch`) | Multi-escala (**5x, 10x, 20x, 40x**) | Ideal para superpixels de áreas variáveis (especialmente ISEC). |
| **H-Optimus-1** | `ViT-g/14` (1.1B) | **1536** (`[CLS]`) | Fixo **20x** ($0.50\text{ MPP}$) | *Upper bound* de escala gigante (1.1B params) em 20x. |

*(Excluídos: Phikon-v2 e Midnight-12k/92k por contaminação com TCGA; CONCH v1.5 por foco Vision-Language; Prov-GigaPath por redundância com H-Optimus-1 no nível de patch e concorrência do LongNet com os agregadores MIL).*

## 2. As 5 Famílias de Modelos MIL
1. **Atenção Clássica:** **ABMIL** (*Attention-Based Deep MIL*)
2. **Atenção com Clustering / Pseudo-rótulos:** **CLAM** (*Clustering-constrained Attention MIL*)
3. **Destilação / Pseudo-Bags:** **DTFD-MIL** (*Double-Tier Feature Distillation MIL*)
4. **Transformers / Contexto Espacial:** **TransMIL** (*Transformer-based MIL*)
5. **State Space Models (SSM):** **MambaMIL** (*Mamba-based MIL*)

## 3. Datasets Previstos

| Dataset | Origem / Acesso | Tarefa / Classes | Formato & Tipo de Lâmina |
| :--- | :--- | :--- | :--- |
| **TCGA-RCC** | Público (GDC) | Multiclasse — 3 subtipos renais (`KIRC`, `KIRP`, `KICH`) | `.svs` H&E FFPE (ressecção cirúrgica) |
| **TCGA-NSCLC** | Público (GDC) | Binária — 2 subtipos pulmonares (`LUAD` vs. `LUSC`) | `.svs` H&E FFPE (ressecção cirúrgica) |
| **APOL1 (Lab)** | Privado / Institucional | Binária — risco genético renal (`2A` vs. `0A + 1A`) | `.tif` H&E MetaSystems `40x` (biópsia renal, múltiplos cortes/paciente) |
| **PANDA** | Público (Kaggle) | Multiclasse / Ordinal — graduação ISUP (`0–5`, 6 classes) | `.tiff` piramidal H&E (biópsia de próstata) |

## 4. Protocolo e Métricas (Validação Cruzada `StratifiedGroupKFold`)
- **Comparação:** `Tiling Quadrado + Otsu` vs. `SLIC` vs. `ISEC` (mantendo o FM fixo).
- **Métrica Principal:** **AUC-ROC** (média $\pm$ desvio padrão entre folds; Macro-AUC OvR em multiclasse).
- **Métricas Secundárias:** **AUPRC**, **Macro F1-Score**, **Balanced Accuracy**, **Teste Pareado de Wilcoxon** (*fold-a-fold*).
- **Eficiência:** Tamanho médio da bag ($\bar{N}$), pico de **VRAM (GB)** e tempo por época/lâmina.
# Comparativo SLIC vs. ISEC (Segmentação de Superpixels em ~1.25x)

- **SLIC:** `n_segments=500`, `compactness=10.0`, `min_area_ratio=0.15`
- **ISEC:** `f_order=11`, `step=0.05`, `nit=6`, `min_area_ratio=0.15`

| Classe | Paciente | Dimensão (~1.25x) | SLIC (M válidos) | SLIC Tempo | SLIC Área Med. | ISEC (M válidos / raw) | ISEC Tempo | ISEC Área Med. (Máx.) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KIRC** | `TCGA-A3-3346` | `1738x2195` | 497 | 3.20s | 3553 px | 1021 / 1086 | 64.30s | 276 px (898520) |
| **KIRC** | `TCGA-AS-3777` | `3297x745` | 459 | 1.81s | 665 px | 338 / 354 | 80.16s | 218 px (77607) |
| **KIRP** | `TCGA-DW-7836` | `2937x2205` | 492 | 4.80s | 2668 px | 2050 / 2336 | 181.66s | 271 px (85532) |
| **KIRP** | `TCGA-HE-A5NL` | `1625x1387` | 484 | 1.79s | 1333 px | 833 / 896 | 35.08s | 255 px (148132) |
| **KICH** | `TCGA-NP-A5B3` | `1079x1693` | 495 | 1.30s | 492 px | 312 / 335 | 21.92s | 254 px (52541) |
| **KICH** | `TCGA-NP-A5GZ` | `2697x1996` | 485 | 3.94s | 2419 px | 1283 / 1454 | 138.78s | 265 px (145305) |

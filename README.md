# Russian enterprises Bankruptcy Dataset

[![License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

An open dataset of financial ratios and bankruptcy labels for 1,251 Russian enterprises (construction and manufacturing industries), built on top of the [Russian Financial Statements Database (RFSD)](https://huggingface.co/datasets/irlspbru/RFSD) and manually labeled using the [Unified Federal Register of Bankruptcy Information (EFRSB)](https://bankrot.fedresurs.ru/).

- 🏗️ 1,251 firms, construction and manufacturing industries, financial years 2021–2023
- ⚖️ 43 bankrupt firms out of 1,251 (imbalance ratio ≈ 28) — severely imbalanced, as is typical for real-world bankruptcy data
- 📐 21 financial ratios × 3 years prior to evaluation = 63 features, following the feature design of [Zoričák et al. (2020)](https://doi.org/10.1016/j.econmod.2019.04.003) / [Drotár et al. (2019)](https://doi.org/10.1016/j.dib.2019.104360) for cross-country comparability
- 🔓 Released under CC BY 4.0, same permissive license as its source data

This dataset was built as part of a bachelor's thesis on ML-based bankruptcy prediction for Russian enterprises (NUST MISIS, 2026).

## Repository Structure

```
data/
  raw/                                    # subset of RFSD, 1,251 firms, 2021-2023
    financial_statements_2021.csv
    financial_statements_2022.csv
    financial_statements_2023.csv
    bankruptcy_labels.csv                 # inn -> bankrupt (0/1), labeled via EFRSB
  processed/
    russian_bankruptcy_dataset.csv        # final anonymized dataset (V1..V63)
    data_dictionary.csv                   # V1..V63 -> ratio, year, formula
scripts/
  build_dataset.py                        # recomputes data/processed from data/raw
```

## Quick Start

```python
import pandas as pd

df = pd.read_csv('data/processed/russian_bankruptcy_dataset.csv')
labels = pd.read_csv('data/raw/bankruptcy_labels.csv')
```

To reproduce the ratio computation from raw statements:

```bash
pip install -r requirements.txt
python scripts/build_dataset.py
```

## Data

### `data/raw/` — source financial statements

A subset of RFSD covering 2021–2023 for 1,251 firms (OKVED sections C — manufacturing, F — construction). Columns named `line_XXXX` correspond to Russian Accounting Standards (RAS) balance sheet and income statement line items; full line definitions are available in the [official RFSD repository](https://github.com/irlcode/RFSD) (`aux_data/descriptive_names_dict.csv`). The files also include firm identifiers (INN, OGRN tax/registration numbers) and metadata (region, industry code, incorporation date, etc.) — this is public information from the Unified State Register of Legal Entities (EGRUL) and mandatory financial disclosures, not personal data of individuals.

`bankruptcy_labels.csv` contains the `bankrupt` label (0/1), assigned manually based on the firm's presence in the EFRSB bankruptcy register as of 2024.

### `data/processed/` — final dataset

`russian_bankruptcy_dataset.csv`: 1,251 rows × 70 columns.

| Column(s) | Description |
|---|---|
| `id` | Row index (INN removed — anonymized) |
| `V1`–`V63` | 21 financial ratios × 3 years (R-1, R-2, R-3 = 2023, 2022, 2021 respectively). See `data_dictionary.csv` for the full mapping |
| `bankrupt` | Target variable: 1 = bankrupt, 0 = active firm |
| `industry` | `construction` or `manufacture` |
| `evaluation_year`, `year_r1`, `year_r2`, `year_r3` | Evaluation year and the years the ratios are computed from |

**Class balance:** 43 bankrupt firms out of 1,251 (IR ≈ 28); construction: 30/761, manufacture: 13/490.

Ratios fall into four groups — activity, liquidity, profitability, solvency — see `data/processed/data_dictionary.csv` for exact formulas. Two ratios (`LRR`, `WAR`) are always `NaN`: Russian statutory reporting (RAS) does not disclose the wage data required to compute them.

## Methodology

1. Expense line items in the income statement (`line_2120` — cost of goods sold, `line_2330` — interest paid) are stored as negative numbers under RAS; `abs()` is applied before use as denominators.
2. Division is guarded against zero and `NaN` (see `safe_div` in `scripts/build_dataset.py`).
3. Employee count (`line_6100`) is used only when > 0.
4. Final columns are renamed to `V1`–`V63`, mirroring the naming convention of the Slovak benchmark by Zoričák et al. (2020), to make models trained on either dataset directly comparable.

## License

- **Data** (`data/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — this dataset is derived from RFSD, also CC BY 4.0. If you reuse it, please attribute RFSD (see Citation below) and this repository.
- **Code** (`scripts/`): [MIT](LICENSE)

## Citation

If you use this dataset, please cite the source data and methodology it builds on.

**Source data — RFSD:**
```bibtex
@article{bondarkov2025rfsd,
  title={{R}ussian {F}inancial {S}tatements {D}atabase},
  author={Bondarkov, Sergey and Ledenev, Victor and Skougarevskiy, Dmitriy},
  journal={Scientific Data},
  doi={10.1038/s41597-025-05150-1},
  year={2025},
  volume={12},
  issue={1}
}
```

**Feature design — Zoričák et al.:**
```bibtex
@article{zoricak2020bankruptcy,
  title={Bankruptcy prediction for small- and medium-sized companies using severely imbalanced datasets},
  author={Zori{\v{c}}{\'a}k, Martin and Gnip, Peter and Drot{\'a}r, Peter and Gazda, Vladim{\'i}r},
  journal={Economic Modelling},
  volume={84},
  pages={165--176},
  year={2020},
  doi={10.1016/j.econmod.2019.04.003}
}

@article{drotar2019dataset,
  title={Small- and medium-enterprises bankruptcy dataset},
  author={Drot{\'a}r, Peter and Gnip, Peter and Zori{\v{c}}ak, Martin and Gazda, Vladim{\'i}r},
  journal={Data in Brief},
  volume={25},
  pages={104360},
  year={2019},
  doi={10.1016/j.dib.2019.104360}
}
```

**This repository:**
```bibtex
@misc{kharitonova2026bankruptcy,
  title={Russian enterprises Bankruptcy Dataset},
  author={Kharitonova, Milana},
  year={2026},
  howpublished={\url{https://github.com/miiidved/russian-bankruptcy-dataset.git}}
}
```

## Sources & Acknowledgments

- **RFSD**: [Hugging Face](https://huggingface.co/datasets/irlspbru/RFSD) · [GitHub](https://github.com/irlcode/RFSD) · [paper](https://doi.org/10.1038/s41597-025-05150-1) · License: CC BY 4.0. Authors: Sergey Bondarkov, Viktor Ledenev, Dmitriy Skougarevskiy (European University at St. Petersburg).
- **Bankruptcy labels**: [EFRSB](https://bankrot.fedresurs.ru/), the official Russian federal register of bankruptcy information.
- **Feature methodology**: Zoričák, M., Gnip, P., Drotár, P., & Gazda, V. (2020). *Bankruptcy prediction for small- and medium-sized companies using severely imbalanced datasets.* Economic Modelling, 84, 165–176. https://doi.org/10.1016/j.econmod.2019.04.003, and the companion data descriptor Drotár, P., Gnip, P., Zoričak, M., & Gazda, V. (2019). *Small- and medium-enterprises bankruptcy dataset.* Data in Brief, 25, 104360. https://doi.org/10.1016/j.dib.2019.104360 (Technical University of Košice, Slovakia). Both are licensed under CC BY 4.0; only the 21-ratio × 3-year feature design was adopted here — no data from these publications is included in this repository.

## Author

Milana Kharitonova — NUST MISIS, Bachelor's thesis, 2026.

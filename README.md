# The Virtue of Complexity in Return Prediction

This project reproduces Table I and Figures 7–11 of Kelly, Malamud and Zhou using monthly CRSP equity returns from WRDS. It compares the paper’s sample through December 2020 with a 24-month holdout from January 2024 through December 2025. The rolling models continue to train on intervening observations. The final analysis uses **5,061 matched random-feature draws** in the 12-, 60- and 120-month training windows. The project originally planned 10,000 draws and closed at the saved count. [Journal article and replication archive](https://onlinelibrary.wiley.com/doi/10.1111/jofi.13298#support-information-section)

The [Jupyter notebook](Kelly_Malamud_Zhou_WRDS.ipynb), [validation report](Final%20WRDS%20Validation%20-%205061%20Draws.pdf) and [PowerPoint](Validation%20of%20The%20Virtue%20of%20Complexity.pptx) present the published results, the historical WRDS estimates and the 2024–2025 test. The holdout intervals use paired three-month block resampling of the same 24 monthly returns.

The [final Fordham paper](The%20Virtue%20of%20Complexity%20in%20Return%20Prediction%20-%20Final%20-%205061%20Draws.pdf) and [downloadable LaTeX bundle](The%20Virtue%20of%20Complexity%20in%20Return%20Prediction%20-%20Final%20-%205061%20Draws%20-%20LaTeX.zip) capture the 5,061-draw edition. To edit it on GitHub, open the [LaTeX source folder](paper/). The main file is [paper.tex](paper/paper.tex), and the empirical tables and their interpretation are in [results.tex](paper/results.tex). To rebuild locally, run `latexmk -pdf -outdir=build paper.tex` from the `paper` directory.

For the group’s working draft, edit [the manuscript in the group’s original format](paper/group-draft/paper.tex). Its results section links to five figures comparing the journal exhibits with the historical WRDS replication and the 2024–2025 holdout. [Read the working PDF](paper/group-draft/group-draft.pdf) or [download the LaTeX project](paper/group-draft/group-draft-latex.zip).

Across the three training windows, nonlinear ridge attained historical out-of-sample R² of 0.594%, 0.446% and 0.299%, compared with the published 0.6%, 0.5% and 0.3%. In 2024–2025, linear ridge achieved a higher R² and a higher timing Sharpe ratio at each window length. All six 95% intervals for the paired model differences included zero.

The final checkpoint contains every seed from 1 through 5,061 exactly once. Seeds 1–970 ran on the CPU and seeds 971–5,061 used the Intel Arc/CPU implementation. The input and solver fingerprint is `7d3eddb72f45742142248c72`. The SHA-256 of the sorted seed IDs as little-endian 32-bit integers is `8e8f6519c7d4a61910fb0eba043b5dd2b6902658aabc67520c6998224e55f90d`.

The published figure panels are © 2023 Bryan Kelly, Semyon Malamud and Kangying Zhou, licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The accompanying WRDS charts show this project’s estimates.

## Prepare local inputs

The repository includes the five published reference images under `data/paper_figures/`. Supply the raw research inputs locally under `data/`. The loader checks the MATLAB file and both Excel vintages against the SHA-256 values in [kmz_data.py](kmz_data.py). Preserve the original workbook bytes when downloading them.

| Local file | Source |
| --- | --- |
| `GYdata.mat` | `EmpiricalAnalysis/Step1_Predictions/GYdata.mat` in the authors’ replication archive. [Supporting information](https://doi.org/10.1111/jofi.13298) |
| `PredictorData2020.xlsx` | Archived Goyal–Welch workbook through December 2020. [2020 workbook](https://drive.google.com/file/d/1ACbhdnIy0VbCWgsnXkjcddiV8HF4feWv/view) |
| `PredictorData2025.xlsx` | Updated workbook for Goyal and Welch (2008), through December 2025. [Author’s data page](https://sites.google.com/view/agoyal145) |
| `crsp_msp500_vwretd_1926_2020.csv` | Monthly `date,vwretd` from WRDS `crsp.msp500`. Export the query below using an account with CRSP access. |
| `crsp_msp500_v2_2020_2025.csv` | The loader fetches this from WRDS `crsp.msp500_v2` when the cache is absent, after comparing the legacy extract to WRDS. |
| `paper_figures/figure_7.png` through `paper_figures/figure_11.png` | The notebook displays these published panels next to the replication. Figures 7–11 appear on journal pages 490, 491, 492, 493 and 496. [Paper](https://doi.org/10.1111/jofi.13298) |

For the legacy CSV, export the rows in date order with column headers and decimal total returns. The login accepts `WRDS_USERNAME` and a PostgreSQL password file, or prompts interactively.

```sql
SELECT caldt AS date, vwretd
FROM crsp.msp500
WHERE caldt >= '1926-01-01' AND caldt < '2021-01-01'
ORDER BY caldt;
```

## Run and verify

The reference environment uses Python 3.11. To reproduce the 5,061-draw analysis from a fresh clone, prepare the inputs above, then run these commands in Windows PowerShell from the project root. Select the same environment as the kernel in your Jupyter frontend.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python kmz_run.py --workers 5 --backend cpu --draw-limit 5061
python kmz_run.py --accept-current 5061 --expected-seed-sha256 8e8f6519c7d4a61910fb0eba043b5dd2b6902658aabc67520c6998224e55f90d
python kmz_verify.py
```

The coordinator saves complete draws under `.kmz_run/` and updates the notebook every 50 draws after the initial checkpoints. With the local inputs present, `python kmz_run.py --status` shows the saved state. The coordinator recognizes an accepted final checkpoint on restart. Run `python kmz_verify.py --interim` to check the saved notebook on its own. Run `python kmz_verify.py` with the local inputs and checkpoint blocks to verify the final seed set and independently rebuild the exhibits.

`--backend arc` enables the hybrid implementation tested on Windows with Intel Arc graphics, a double-precision OpenCL driver, MinGW-w64 GCC on `PATH` and the SciPy OpenBLAS wheel. The reference CPU backend uses the Python dependencies alone. After completion, `python kmz_powerpoint.py --render` builds the PowerPoint and slide previews. This step also needs the Codex presentation runtime and its `container_tools` directory, configurable with `KMZ_CODEX_RUNTIME` and `KMZ_PRESENTATION_TOOLS`.

To regenerate the final report on Windows, install the PDF and HTML-table dependencies in the same environment. The PDF uses the Segoe UI and Georgia fonts supplied with Windows.

```powershell
python -m pip install reportlab pypdf lxml
python .kmz_run/prelim_report/build_report.py --notebook Kelly_Malamud_Zhou_WRDS.ipynb --expected-draws 5061 --final --output "Final WRDS Validation - 5061 Draws.pdf"
```

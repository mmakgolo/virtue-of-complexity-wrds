# The Virtue of Complexity in Return Prediction

This project reproduces Table I and Figures 7–11 of Kelly, Malamud and Zhou using monthly CRSP equity returns from WRDS. It compares the paper’s sample through December 2020 with a 24-month holdout from January 2024 through December 2025. The rolling models continue to train on intervening observations. The experiment targets 10,000 independent random-feature draws with 12-, 60- and 120-month training windows. [Journal article and replication archive](https://onlinelibrary.wiley.com/doi/10.1111/jofi.13298#support-information-section)

Open [the Jupyter notebook](Kelly_Malamud_Zhou_WRDS.ipynb) to see the comparisons. Each saved result shows its draw count. The holdout intervals use paired three-month block resampling of the same 24 monthly returns. The [PowerPoint](Validation%20of%20The%20Virtue%20of%20Complexity.pptx) initially presents an interim checkpoint of 21 draws. The completed presentation identifies its 10,000-draw sample on the title slide.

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

The reference environment uses Python 3.11. From the project root in Windows PowerShell, create an isolated environment and start the CPU run. Select the same environment as the kernel in your Jupyter frontend.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python kmz_run.py --workers 5 --backend cpu
```

The coordinator saves complete draws under `.kmz_run/` and updates the notebook every 50 draws after the initial checkpoints. Rerun the command to resume those checkpoints. A fresh clone starts a new run. With the local inputs present, `python kmz_run.py --status` shows progress. Run `python kmz_verify.py --interim` to check the saved notebook or `python kmz_verify.py` to verify all 10,000 seed IDs and rebuild the final exhibits.

`--backend arc` enables the hybrid implementation tested on Windows with Intel Arc graphics, a double-precision OpenCL driver, MinGW-w64 GCC on `PATH` and the SciPy OpenBLAS wheel. The reference CPU backend uses the Python dependencies alone. After completion, `python kmz_powerpoint.py --render` builds the PowerPoint and slide previews. This step also needs the Codex presentation runtime and its `container_tools` directory, configurable with `KMZ_CODEX_RUNTIME` and `KMZ_PRESENTATION_TOOLS`.

For the 6,000-draw preliminary PDF, set `KMZ_PDF_PYTHON` to a Python executable with the Codex PDF dependencies and run `python .kmz_run/prelim_report/publish_6000.py` in a separate terminal before the milestone. It calls `kmz_capture.py` to freeze the notebook, then [.kmz_run/prelim_report/build_report.py](.kmz_run/prelim_report/build_report.py) to render the PDF. This capture targets the recorded input and solver fingerprint `7d3eddb72f45742142248c72`.

# MetroPT-3 project: Isolation Forest vs threshold rule for compressor air leaks

Course: Artificial Intelligence in Maintenance, GJU (Dr Sahar Qaadan). Dataset 10, MetroPT-3 (UCI, https://doi.org/10.24432/C5VW3R).

**Question:** can an unsupervised detector trained only on normal compressor operation flag the documented air leaks, and how does it compare with a simple threshold rule (detected leaks, false alarms per day)?

## Run in Google Colab (easiest, no Python knowledge)
1. Go to https://colab.research.google.com, choose **File > Upload notebook**, pick `MetroPT3_Project.ipynb`.
2. Click **Runtime > Run all**.
3. When a file button appears, upload `MetroPT3_AirCompressor_.csv` (about 218 MB, one minute).
4. Wait. Expected runtime: about 1 minute of computing on a laptop, about 3 to 6 minutes on free Colab including the upload.
5. Tables appear in the `results/` folder and figures in `figures/` (left panel, folder icon). Download them if needed.

The notebook contains all code itself (copied from `src/`), so it needs nothing else.

## Run locally
```
pip install -r requirements.txt
python src/pipeline.py MetroPT3_AirCompressor_.csv     # about 30 s, writes results/*.csv and results/state.pkl
python src/make_figures.py                             # about 20 s, writes figures/*.png
```
Or open the notebook with `jupyter notebook MetroPT3_Project.ipynb` (put the CSV in the same folder).

## Files
```
MetroPT3_Project.ipynb      Colab notebook (executed copy, numbered sections 0-16)
MetroPT3_Report.docx / .pdf Paper written in the MDPI template you supplied (15 pages incl. appendix)
MetroPT3_Presentation.pptx  9 slides with speaker notes
Student_Guide.md            How to run, glossary, 10 likely questions, checklist
README.md, requirements.txt
src/
  config.py       all settings: signals, failure windows, split dates, alarm rule, thresholds budget
  data.py         memory-safe loading and 5-minute aggregation, missing-interval statistics
  labeling.py     interval labels, screened buffers, train/validation/test split
  models.py       Model A (threshold rule), Model B (Isolation Forest)
  evaluation.py   flags -> alarms, event detection, false alarms, interval metrics, threshold tuning
  experiments.py  comparison table, sensitivity, assumption checks, feature drivers, frozen-signal runs
  plotting.py     all figures        cases.py   the mistake case studies
  pipeline.py     runs everything    make_figures.py   makes all figures
figures/          fig01-fig15 (PNG, 300 dpi)
results/          CSV tables of every reported number
tools/            scripts that built the notebook, report and slides (not needed to run the study)
```

## Where the failure dates come from
No failure-report file was supplied. The four air-leak windows were copied from the official UCI page of the dataset (https://archive.ics.uci.edu/dataset/791/metropt+3+dataset, "Failure information") and are in `src/config.py`. The note "Maintenance on 30Apr at 12:00" is printed on the row of leak 2 in the flattened UCI table; 30 April cannot follow a late-May leak, so we read it as a typo for 30 May (no effect). Leak 1 then has no stated maintenance. The other reading (note belongs to leak 1) is tested: it lowers the false alarms by 3 (Table 8 of the paper, `results/assumption_checks.csv`). Please confirm.

## Reproducibility
`SEED = 42`. Results in the report were produced with Python 3.12, pandas 3.0, scikit-learn 1.9, matplotlib 3.11. Other versions may change the last decimals of the Isolation Forest scores.

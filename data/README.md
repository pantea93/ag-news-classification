# Obtain the dataset

Download the **AG News Classification Dataset** from:
https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

Extract `train.csv` and `test.csv` here, or set `DATA_DIR` in the notebook to
their actual directory. The optional notebook extraction cell also accepts a ZIP.
The files must have columns `Class Index`, `Title`, `Description`.

The original training file has 120,000 rows; the official test has 7,600.
Do not concatenate them. The training workflow reads only `train.csv`.
The optional final-evaluation function reads `test.csv` after model selection.

This repository does not redistribute the raw dataset. Consult the source's
licensing and usage conditions. Never commit `kaggle.json` or access tokens.

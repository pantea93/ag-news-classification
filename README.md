# AG News Classification with BiLSTM and DistilBERT

An applied NLP project comparing recurrent neural networks with a fine-tuned
pretrained Transformer for four-class news classification.

**Author:** Pantea Hosseini · Originally developed for NMTAFE AT4 Part 2

The simulated use case is an editorial assistant that suggests **World,
Sports, Business, or Sci/Tech** for an incoming article. The project covers data
quality checks, a shared validation split, seven experiments, checkpointing,
final evaluation and an automation demonstration with an openly reported error.

## Final results

| Selected model | Training articles | Validation accuracy | Official test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Bidirectional LSTM — RNN-004 | 108,000 | 92.15% | **91.28%** | 0.9127 |
| Fine-tuned DistilBERT — TRANS-002 | 108,000 | 94.975% | **94.33%** | 0.9434 |

DistilBERT improved official test accuracy by **3.05 percentage points**.
These are saved results from the original Colab experiments, not new training
results produced during repository preparation. New reruns are stored separately.

![Recorded official test accuracy](figures/test_accuracy.png)

**Start with the [explained notebook](notebooks/AG_News_Classification.ipynb).**
It opens with a results walkthrough; the optional training workflow follows.

## What the project demonstrates

- Comparing LSTM/BiLSTM and pretrained DistilBERT under the same split.
- Checking duplicates, conflicting labels, class balance and test overlap.
- Fitting the RNN vocabulary on the training partition only.
- Running pilot experiments before full-data training.
- Comparing architecture, dropout and preprocessing changes.
- Saving best/last checkpoints and resuming completed epochs.
- Separating validation-based model selection from final testing.
- Analysing confusion matrices and reporting confident mistakes honestly.

## Dataset and split

Source: [Kaggle AG News Classification Dataset](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset).
Inputs combine the article title and description. Labels 1–4 are converted to 0–3.
The raw dataset and trained weights are not included in this repository.

| Partition | Articles | Purpose |
|---|---:|---|
| Training | 108,000 | Fit model parameters and the RNN vocabulary |
| Validation | 12,000 | Compare experiments and select checkpoints |
| Official test | 7,600 | Final evaluation after model selection |

The training/validation split uses the first of ten stratified grouped folds
with seed 42. This is **one fixed split, not ten-fold model evaluation**.
The official training and test datasets were **not combined**.

There were 151 repeated training rows beyond the first and 22 groups with
conflicting labels. Records were retained, but matching normalised-text groups
were confined to a single training/validation partition. Thus **grouping was
used, not deduplication by removal**. The test audit found 10 articles matching
training text and none matching validation text. On the other 7,590 articles,
accuracy was approximately **91.26%** for BiLSTM and **94.32%** for DistilBERT.
The exact-match audit does not establish the absence of near-duplicates.

## Experiments

| Run | Change | Training articles | Best validation accuracy |
|---|---|---:|---:|
| RNN-001 | LSTM pilot | 10,000 | 83.2583% |
| RNN-002 | Full-data LSTM | 108,000 | 91.7333% |
| RNN-003 | Bidirectional LSTM | 108,000 | 91.8500% |
| RNN-004 | BiLSTM classifier dropout 0.5 | 108,000 | 92.1500% |
| TRANS-001 | DistilBERT pilot | 10,000 | 92.0167% |
| TRANS-002 | Full-data DistilBERT | 108,000 | 94.9750% |
| TRANS-003 | HTML-entity cleaning | 108,000 | 94.7917% |

More training data substantially improved the LSTM. Higher dropout improved
the observed BiLSTM run. HTML-entity cleaning did not improve the observed
DistilBERT result. These are **single-seed comparisons**, not statistically
established effects. Pretraining gives DistilBERT external language knowledge.

![Recorded learning curves](figures/selected_model_learning_curves.png)

The selected BiLSTM has 4,105,220 trainable parameters. DistilBERT has
66,956,548. Their recorded training-plus-validation epoch totals were 3.37 and
17.10 minutes respectively on a Tesla T4, excluding setup and checkpoint saving.

## Run the notebook

### Results review without a GPU

1. Download or clone the complete repository and keep its folder structure.
2. Install the lightweight dependencies:
   ```bash
   python -m pip install -r requirements-review.txt
   ```
3. Start Jupyter and open `notebooks/AG_News_Classification.ipynb`.
4. Keep `RUN_TRAINING=False` and `RUN_FINAL_TEST=False`, then run all cells.

This loads bundled recorded results, generates comparison plots and displays
the recorded demonstration. It does **not** download a model or run inference.

### Train in Google Colab or another GPU environment

1. Make the **full repository folder** available in the runtime. In Colab,
   upload/extract the project ZIP to `/content`, or clone your GitHub repository.
   Uploading only the notebook is insufficient because it imports `src` and reads
   bundled results. Set `REPO_ROOT` if automatic discovery cannot locate the folder.
2. Install `requirements.txt`. Choose a PyTorch build appropriate for your CUDA
   runtime. The version ranges are guidance, not a historical environment lockfile.
3. Download the dataset from Kaggle. Put `train.csv` and `test.csv` in `data/`,
   or set `DATA_DIR`. Alternatively set `DATA_ZIP` to the Kaggle archive.
4. Set `WORK_DIR` to a new folder. In Colab, you may mount Drive and use a Drive
   path to preserve checkpoints through runtime resets.
5. Set `RUN_TRAINING=True`, choose `EXPERIMENTS_TO_RUN`, and run in order.
   Each experiment initialises a fresh model or resumes its own checkpoint.
6. Review validation findings and freeze the selection. Enable `RUN_FINAL_TEST`
   only for final evaluation; do not repeatedly tune against its results.

The selected historical weights are not bundled, so the repository does not
offer ready-to-run pretrained inference. New training creates its own weights.
Original split/vocabulary files are also not bundled. To reuse the original
split, copy its saved CSV and JSON into `WORK_DIR/metadata` before preparing data.

## Repository contents

| Path | Purpose |
|---|---|
| `notebooks/AG_News_Classification.ipynb` | Explained results review and optional experiment workflow |
| `src/data.py` | CSV checks, grouped split, training-only vocabulary and preprocessing |
| `src/experiments.py` | Model definitions, training, checkpointing and final evaluation |
| `src/reporting.py` | CPU-only results and plot helpers |
| `configs/experiments.json` | Explicit settings for all seven experiments |
| `results/recorded/` | Evidence extracted from the uploaded notebook's saved outputs |
| `figures/` | Recorded learning curves and comparison figures |
| `docs/REPRODUCIBILITY.md` | Provenance, validation and reproducibility limits |
| `tests/` | Data-leakage controls and result-consistency checks |

## Limitations and the automation demonstration

Business and Sci/Tech overlap and remain the main source of errors.
In four illustrative articles, the recorded model routed a **tennis championship
article to World** with softmax score **0.981140**. The input and label mapping
were checked; the prediction repeated. The failure is retained in the notebook.

Softmax scores are uncalibrated and cannot guarantee correct routing. The four
examples are not a benchmark. Human review, correction logging and monitoring
would be needed before a workplace pilot. No production deployment, staff time
savings or measured business benefit is claimed.

## Validation and reproducibility

The repository preparation checked the results-review execution, Python syntax,
data splitting, vocabulary isolation, archive safety and agreement between saved
confusion matrices and aggregate metrics. **The refactored GPU training path has
not been executed here**, and historical numerical results are not claimed to
come from that refactored code. See [reproducibility notes](docs/REPRODUCIBILITY.md).

Run the CPU checks after installing the data dependencies:
```bash
python -m unittest discover -s tests -v
```

Do not commit datasets, credentials or large checkpoints. `.gitignore` excludes
them. No repository licence is selected here; dataset and pretrained-model
licences remain separate and should be reviewed before redistribution.

## Attribution

This is an academic portfolio project. ChatGPT assisted with planning, code,
explanations, troubleshooting, interpretation, refactoring and documentation.
The original experiments were run in Google Colab by the author. The author is
responsible for reviewing and explaining the work.

- [AG News dataset](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
- [DistilBERT model](https://huggingface.co/distilbert/distilbert-base-uncased)
- [Hugging Face text classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)

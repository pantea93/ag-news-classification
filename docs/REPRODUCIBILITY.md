# Provenance and reproducibility

## Historical evidence versus new execution

The source is the uploaded `AT4_AGNews (1).ipynb` research notebook.
`results/recorded/source_notebook_evidence.json` stores its SHA256 digest,
original cell indices, source-cell hashes and saved textual outputs. Original
Drive paths in this evidence are replaced by `<original-project-directory>`.
The two original figure images are decoded directly from its saved PNG outputs.
No new training was performed to manufacture or replace historical results.

`experiment_summary.csv` is extracted from the source's displayed summary table;
its values retain that table's precision. The original saved confusion matrices
contain integer counts, so full-test accuracy and macro F1 are recomputed exactly
from these matrices. The non-overlapping scores retain six decimal places shown
in the original table, not unobserved extra precision. Demo descriptions are
recovered from the original source literals rather than truncated table cells.

Only the last RNN and Transformer training logs survive in their reused source
cells. The package therefore does not invent complete per-epoch CSV histories
for every experiment. The original epoch files, split assignments, vocabulary,
checkpoint weights and per-test-article predictions remain outside this package.

## What was changed

The original notebook was an iterative workspace: the settings cells had been
changed to RNN-004 and TRANS-003, while some prerequisite cells still constructed
earlier models or referred to variables defined later. Running it linearly could
mislabel a run or fail. The portfolio notebook replaces these dependencies with
named experiment configurations and reusable functions. It adds explanatory
Markdown, results-review defaults and separate training/final-test switches.

The source data preparation, token rules, architecture dimensions, selection
criterion, optimisers, early stopping, mixed precision and checkpoint policy are
represented explicitly. Review results are loaded from CSV/JSON, not attached
as misleading historical output beneath newly edited training code.

## Environment and rerun limits

The recorded original environment is in `original_environment.json`: Python
3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, Transformers 5.22.1 and a
Tesla T4, as printed in the source notebook. These are recorded observations,
not a claim that these exact packages can be installed in every environment.

`requirements.txt` supplies broad dependency ranges. It is not an exact lockfile.
Different library versions, pretrained revisions and GPU kernels can change
results despite seed 42. New training records its environment and fixes the
resolved pretrained revision across the new Transformer runs.

The historical pretrained commit hash and full split files were not present in
the uploaded notebook. New code cannot establish bitwise reproduction without
these original assets. It can generate a fresh split using the documented
strategy, or reuse copied original split CSV/JSON after checking the file hash.

## Checkpoint handling

New runs go to `runs/` by default. Never point `WORK_DIR` at `results/recorded` or
the original checkpoints. A changed config is rejected when resuming an existing
new run. Checkpoints save model, optimiser, scaler, scheduler when applicable,
random states, history and selection metadata at completed epoch boundaries.

The refactor's checkpoint schema is distinct from the original notebook schema;
do not mix original and new checkpoint files in a run directory. The recorded
scores can be inspected without any checkpoint. Only load your own trusted
pickle-based `.pt` files. Checkpoint training state is deliberately not committed.

## Validation performed during preparation

See `validation_report.json` for the exact checks executed. The results-review
notebook is executed in source order with training and test inference disabled.
The CPU tests exercise grouped-split reuse and overlap checks, training-only
vocabulary fitting, entity cleaning, safe extraction and metrics consistency.

PyTorch, Transformers, raw CSV data and trained weights were unavailable in the
preparation environment. GPU forward/backward passes, checkpoint resume and
full training therefore remain unverified in the refactored path. These limits
are visible in both the README and notebook; syntax validation is not presented
as evidence of trained-model equivalence.

## Academic integrity and publication

The original project instructions restrict sharing actual assessment solutions
with peers. This package is for portfolio review; make sure public publication
is consistent with course requirements. Instructor policies and assessment forms
are not bundled. Keep the repository private while any course restriction applies.
The package makes no claim of lecturer sign-off, deployment or policy compliance.

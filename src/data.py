"""Data preparation shared by the notebook and model experiments.

The official test CSV is deliberately not read by prepare_data().
"""
import hashlib
import html
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
import sklearn

LABEL_NAMES = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
TOKENIZER_VERSION = "lowercase_words_punctuation_v1"


def write_json(path, value):
    """Write portable JSON, creating its parent directory if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalise_text(text):
    """Apply the original whitespace normalisation; preserve case/punctuation."""
    return re.sub(r"\s+", " ", text).strip()


def text_key(text):
    return hashlib.sha256(normalise_text(text).casefold().encode("utf-8")).hexdigest()


def tokenize_rnn(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def clean_news_text(text):
    """The TRANS-003 ablation only: repair numeric HTML entities and decode."""
    text = re.sub(r"(?<!&)#(\d+|[xX][0-9a-fA-F]+);", r"&#\1;", text)
    return normalise_text(html.unescape(text))


def read_articles(path):
    """Validate a Kaggle CSV and derive model inputs and duplicate groups."""
    raw = pd.read_csv(path)
    columns = ["Class Index", "Title", "Description"]
    if list(raw.columns) != columns:
        raise ValueError(f"Expected columns {columns}; received {list(raw.columns)}")
    if raw.isna().any().any() or not raw["Class Index"].isin([1, 2, 3, 4]).all():
        raise ValueError("Missing values or invalid class labels found.")
    frame = raw.copy()
    frame["source_row"] = np.arange(len(frame))
    frame["label"] = frame["Class Index"] - 1
    frame["text"] = (
        frame["Title"].str.strip() + " " + frame["Description"].str.strip()
    ).map(normalise_text)
    if not frame["text"].str.len().gt(0).all():
        raise ValueError("Empty model input found.")
    frame["text_group"] = frame["text"].map(text_key)
    return frame


def extract_dataset(zip_path, destination):
    """Extract only the required CSV files; reject unsafe archive paths."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for item in archive.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {item.filename}")
        for name in ["train.csv", "test.csv"]:
            matches = [x for x in archive.infolist() if Path(x.filename).name.lower() == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} in the ZIP.")
            (destination / name).write_bytes(archive.read(matches[0]))
    return destination


def split_training(frame, train_csv, metadata_dir, seed=42):
    """Reuse the saved split, or generate the first stratified grouped fold."""
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    split_path = metadata_dir / "ag_news_split_v1.csv"
    info_path = metadata_dir / "ag_news_split_v1.json"
    digest = file_hash(train_csv)
    if split_path.exists() != info_path.exists():
        raise ValueError("Both saved split files must be present together.")
    if split_path.exists():
        info = json.loads(info_path.read_text())
        if info["dataset_sha256"] != digest or info["seed"] != seed:
            raise ValueError("Saved split belongs to a different dataset or seed.")
        assignment = pd.read_csv(split_path)
    else:
        splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        _, validation_indices = next(splitter.split(
            frame["text"], frame["label"], groups=frame["text_group"]
        ))
        assignment = frame[["source_row"]].copy()
        assignment["split"] = "train"
        assignment.loc[validation_indices, "split"] = "validation"
        info = {
            "dataset_sha256": digest, "seed": seed,
            "method": "StratifiedGroupKFold; first of 10 folds",
            "sklearn_version": sklearn.__version__,
            "group_key": "SHA256 of casefolded whitespace-normalised text",
            "duplicate_policy": "Retain rows; group duplicates within one split",
        }
        assignment.to_csv(split_path, index=False)
        write_json(info_path, info)
    if (len(assignment) != len(frame) or not assignment["source_row"].is_unique
            or set(assignment["source_row"]) != set(frame["source_row"])
            or set(assignment["split"]) != {"train", "validation"}):
        raise ValueError("Invalid split assignments.")
    merged = frame.merge(assignment, on="source_row", validate="one_to_one")
    train = merged.loc[merged["split"] == "train"].reset_index(drop=True)
    validation = merged.loc[merged["split"] == "validation"].reset_index(drop=True)
    if set(train["text_group"]) & set(validation["text_group"]):
        raise ValueError("Duplicate text groups cross the split.")
    return train, validation


def build_vocabulary(train, metadata_dir):
    """Fit only on the full training partition, including for pilot runs."""
    counts = Counter(token for text in train["text"] for token in tokenize_rnn(text))
    tokens = sorted(((t, n) for t, n in counts.items() if n >= 2), key=lambda x: (-x[1], x[0]))
    itos = ["<pad>", "<unk>"] + [t for t, _ in tokens[:29998]]
    record = {"tokenizer_version": TOKENIZER_VERSION, "itos": itos,
              "built_from": "Full training partition only", "pad_idx": 0, "unk_idx": 1}
    path = Path(metadata_dir) / "rnn_vocab_v1.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["itos"] != itos:
            raise ValueError("Saved vocabulary differs; use a new run directory.")
    else:
        write_json(path, record)
    return {token: index for index, token in enumerate(itos)}


def prepare_data(data_dir, work_dir, seed=42):
    """Prepare training/validation data without opening the official test CSV."""
    data_dir, work_dir = Path(data_dir), Path(work_dir)
    metadata_dir = work_dir / "metadata"
    train_path = data_dir / "train.csv"
    frame = read_articles(train_path)
    train, validation = split_training(frame, train_path, metadata_dir, seed)
    vocabulary = build_vocabulary(train, metadata_dir)
    indices, _ = train_test_split(
        np.arange(len(train)), train_size=10000,
        stratify=train["label"], random_state=seed,
    )
    pilot = train.iloc[np.sort(indices)].reset_index(drop=True)
    subset_path = metadata_dir / "rnn_001_train_subset.csv"
    subset = pilot[["source_row"]]
    if subset_path.exists():
        if not pd.read_csv(subset_path).equals(subset):
            raise ValueError("Saved pilot subset differs; use a new run directory.")
    else:
        subset.to_csv(subset_path, index=False)
    summary = {
        "train_articles": len(train), "validation_articles": len(validation),
        "pilot_articles": len(pilot), "training_file_sha256": file_hash(train_path),
        "repeated_rows_beyond_first": int(frame["text_group"].duplicated().sum()),
        "groups_with_conflicting_labels": int(
            frame.groupby("text_group")["label"].nunique().gt(1).sum()),
        "shared_training_validation_groups": 0,
    }
    write_json(metadata_dir / "data_summary.json", summary)
    return {"train": train, "validation": validation, "pilot": pilot,
            "vocabulary": vocabulary, "summary": summary,
            "data_dir": data_dir, "work_dir": work_dir}

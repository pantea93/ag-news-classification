"""Explicit experiment configurations, model definitions and resumable training.

This is a refactor of the submitted research notebook, not a fresh GPU run.
New results go under the chosen work directory, never results/recorded.
"""
import gc
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import LABEL_NAMES, clean_news_text, read_articles, tokenize_rnn, write_json, file_hash


def load_experiment_specs(repo_root):
    return json.loads((Path(repo_root) / "configs/experiments.json").read_text())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RNNDataset(Dataset):
    """Pre-encode text as integer IDs; PAD=0 and UNK=1."""
    def __init__(self, frame, vocabulary, max_length=128):
        self.labels = frame["label"].astype(int).tolist()
        self.sequences = [torch.tensor(
            [vocabulary.get(t, 1) for t in tokenize_rnn(text)[:max_length]] or [1],
            dtype=torch.long,
        ) for text in frame["text"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


def collate_rnn(batch):
    sequences, labels = zip(*batch)
    return (
        pad_sequence(sequences, batch_first=True, padding_value=0),
        torch.tensor([len(s) for s in sequences], dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class RNNClassifier(nn.Module):
    """One-layer LSTM or BiLSTM; state names match the original checkpoints."""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128,
                 dropout=0.3, bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=1,
                            batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * (2 if bidirectional else 1), 4)
        self.bidirectional = bidirectional

    def forward(self, ids, lengths):
        embedded = self.embedding(ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(),
                                       batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        final = torch.cat([hidden[-2], hidden[-1]], dim=1) if self.bidirectional else hidden[-1]
        return self.classifier(self.dropout(final))


class TransformerDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=128):
        self.encodings = tokenizer(frame["text"].tolist(), truncation=True,
                                    max_length=max_length, padding=False)
        self.labels = frame["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        result = {k: v[index] for k, v in self.encodings.items()
                  if k in {"input_ids", "attention_mask"}}
        result["labels"] = self.labels[index]
        return result


def transformed_frame(frame, preprocessing):
    if preprocessing == "original":
        return frame
    if preprocessing != "html_entities_v1":
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    frame = frame.copy()
    frame["text"] = frame["text"].map(clean_news_text)
    return frame


def make_loader(frame, spec, vocabulary, tokenizer, generator=None):
    if spec["family"] == "rnn":
        dataset = RNNDataset(frame, vocabulary, spec["max_length"])
        collator = collate_rnn
    else:
        from transformers import DataCollatorWithPadding
        frame = transformed_frame(frame, spec["preprocessing"])
        dataset = TransformerDataset(frame, tokenizer, spec["max_length"])
        collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    return DataLoader(dataset, batch_size=spec["batch_size"],
                      shuffle=generator is not None, generator=generator,
                      collate_fn=collator, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def forward_batch(model, batch, family, device):
    if family == "rnn":
        ids, lengths, labels = batch
        labels = labels.to(device, non_blocking=True)
        logits = model(ids.to(device, non_blocking=True), lengths)
        return nn.functional.cross_entropy(logits, labels), logits, labels
    inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()
              if key in {"input_ids", "attention_mask", "labels"}}
    output = model(**inputs)
    return output.loss, output.logits, inputs["labels"]


@torch.inference_mode()
def evaluate(model, loader, family, device, mixed_precision=False):
    model.eval()
    total_loss, count = 0.0, 0
    targets, predictions = [], []
    for batch in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=mixed_precision):
            loss, logits, labels = forward_batch(model, batch, family, device)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite evaluation loss.")
        total_loss += loss.item() * len(labels)
        count += len(labels)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(-1).cpu().tolist())
    metrics = {"loss": total_loss / count,
               "accuracy": accuracy_score(targets, predictions),
               "macro_f1": f1_score(targets, predictions, labels=[0, 1, 2, 3],
                                    average="macro", zero_division=0)}
    return metrics, targets, predictions


def atomic_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def random_states(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_random_states(states, generator):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    generator.set_state(states["loader"])
    if torch.cuda.is_available() and states["cuda"] is not None:
        torch.cuda.set_rng_state_all(states["cuda"])


def run_experiment(experiment_id, prepared, repo_root):
    """Run one named configuration; resume completed epochs automatically.

    The official test file is never opened here. Checkpoints are trusted local
    files created by this workflow; do not load unknown pickle checkpoints.
    """
    spec = load_experiment_specs(repo_root)[experiment_id]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = prepared["work_dir"] / "checkpoints" / experiment_id
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(spec["seed"])
    generator = torch.Generator().manual_seed(spec["seed"])
    tokenizer, scheduler = None, None
    mixed = spec["family"] == "transformer" and device.type == "cuda"
    config = {**spec, "experiment_id": experiment_id,
              "data_summary": prepared["summary"],
              "split_sha256": file_hash(prepared["work_dir"] / "metadata/ag_news_split_v1.csv"),
              "vocabulary_sha256": file_hash(prepared["work_dir"] / "metadata/rnn_vocab_v1.json"),
              "torch_version": torch.__version__, "numpy_version": np.__version__,
              "device": str(device), "mixed_precision": mixed}
    config_path = run_dir / "config.json"
    previous = json.loads(config_path.read_text()) if config_path.exists() else None
    if spec["family"] == "rnn":
        model = RNNClassifier(len(prepared["vocabulary"]), spec["embedding_dim"],
                              spec["hidden_dim"], spec["dropout"], spec["bidirectional"])
    else:
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        revision_path = prepared["work_dir"] / "metadata/transformer_revision.json"
        # Fix the downloaded revision across all Transformer experiments.
        revision = (json.loads(revision_path.read_text())["revision"]
                    if revision_path.exists() else spec.get("revision"))
        tokenizer = AutoTokenizer.from_pretrained(spec["model_name"], revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["model_name"], revision=revision, num_labels=4,
            id2label=LABEL_NAMES, label2id={v: k for k, v in LABEL_NAMES.items()})
        resolved_revision = getattr(model.config, "_commit_hash", None)
        if not revision_path.exists():
            write_json(revision_path, {"model_name": spec["model_name"], "revision": resolved_revision})
        config.update(model_revision=resolved_revision, transformers_version=transformers.__version__)
        tokenizer.save_pretrained(run_dir / "tokenizer")
        model.config.save_pretrained(run_dir / "model_config")
    if previous is not None and previous != config:
        raise ValueError("Existing run configuration differs. Choose a new WORK_DIR.")
    write_json(config_path, config)
    write_json(run_dir / "environment.json", {
        "python": sys.version, "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cuda": torch.version.cuda})
    frame = prepared["pilot"] if spec["training_samples"] == 10000 else prepared["train"]
    train_loader = make_loader(frame, spec, prepared["vocabulary"], tokenizer, generator)
    val_loader = make_loader(prepared["validation"], spec, prepared["vocabulary"], tokenizer)
    model.to(device)
    if spec["family"] == "rnn":
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"])
    else:
        from transformers import get_linear_schedule_with_warmup
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if parameter.ndim < 2 or name.endswith(".bias") else decay).append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": spec["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0}], lr=spec["learning_rate"])
        total_steps = len(train_loader) * spec["epochs"]
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * spec["warmup_fraction"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    history, best, best_epoch, stale, start = [], -1.0, 0, 0, 1
    last_path = run_dir / "last.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Checkpoint/config mismatch.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history, best, best_epoch = saved["history"], saved["best_accuracy"], saved["best_epoch"]
        stale, start = saved["epochs_without_improvement"], saved["epoch"] + 1
        restore_random_states(saved["rng_states"], generator)
        del saved
    patience = spec.get("patience")
    for epoch in range(start, spec["epochs"] + 1):
        if patience is not None and stale >= patience:
            break
        started = time.perf_counter()
        model.train()
        loss_sum, correct, count = 0.0, 0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed):
                loss, logits, labels = forward_batch(model, batch, spec["family"], device)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), spec["gradient_clip"],
                                     error_if_nonfinite=not mixed)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= old_scale:
                scheduler.step()
            count += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(-1) == labels).sum().item()
        metrics, _, _ = evaluate(model, val_loader, spec["family"], device, mixed)
        improved = metrics["accuracy"] > best
        if improved:
            best, best_epoch, stale = metrics["accuracy"], epoch, 0
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": loss_sum / count,
                        "train_accuracy": correct / count, "val_loss": metrics["loss"],
                        "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "epoch_seconds": time.perf_counter() - started})
        checkpoint = {"epoch": epoch, "config": config, "model_state": model.state_dict(),
                      "optimizer_state": optimizer.state_dict(),
                      "scheduler_state": scheduler.state_dict() if scheduler else None,
                      "scaler_state": scaler.state_dict(), "history": history,
                      "best_accuracy": best, "best_epoch": best_epoch,
                      "epochs_without_improvement": stale, "rng_states": random_states(generator)}
        if improved:
            atomic_checkpoint(checkpoint, run_dir / "best.pt")
        atomic_checkpoint(checkpoint, last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"{experiment_id} epoch {epoch}: train={correct/count:.2%}, "
              f"validation={metrics['accuracy']:.2%}, F1={metrics['macro_f1']:.4f}", flush=True)
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"experiment_id": experiment_id, "best_epoch": best_epoch,
            "validation_accuracy": best, "checkpoint": str(run_dir / "best.pt")}


def select_by_validation(prepared, experiment_ids):
    """Freeze the best available validation run in each family before testing."""
    choices = {}
    for experiment_id in experiment_ids:
        path = prepared["work_dir"] / "checkpoints" / experiment_id
        if not (path / "best.pt").exists():
            raise FileNotFoundError(f"Missing trained checkpoint: {experiment_id}")
        config = json.loads((path / "config.json").read_text())
        history = pd.read_csv(path / "history.csv")
        best = history.loc[history["val_accuracy"].idxmax()]
        family = config["family"]
        if family not in choices or best["val_accuracy"] > choices[family]["validation_accuracy"]:
            choices[family] = {"experiment_id": experiment_id,
                               "validation_accuracy": float(best["val_accuracy"]),
                               "epoch": int(best["epoch"])}
    if set(choices) != {"rnn", "transformer"}:
        raise ValueError("Train at least one RNN and one Transformer before final selection.")
    path = prepared["work_dir"] / "metadata/final_model_selection.json"
    selection = {"selection_basis": "Best validation accuracy", "selected": choices}
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("A different selection already exists; use a separate run directory.")
    write_json(path, selection)
    return selection


def evaluate_selected(prepared):
    """Evaluate frozen choices on the official test split; no model tuning here."""
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    selection = json.loads((prepared["work_dir"] / "metadata/final_model_selection.json").read_text())
    result_dir = prepared["work_dir"] / "final_test"
    if (result_dir / "summary.csv").exists():
        print("Existing final test results retained.")
        return pd.read_csv(result_dir / "summary.csv")
    test_path = prepared["data_dir"] / "test.csv"
    test = read_articles(test_path)
    training_groups = set(prepared["train"]["text_group"])
    validation_groups = set(prepared["validation"]["text_group"])
    overlaps = test["text_group"].isin(training_groups | validation_groups).to_numpy()
    write_json(result_dir / "audit.json", {
        "test_articles": len(test), "test_sha256": file_hash(test_path),
        "rows_matching_training_text": int(test["text_group"].isin(training_groups).sum()),
        "rows_matching_validation_text": int(test["text_group"].isin(validation_groups).sum()),
        "duplicate_rows_within_test": int(test["text_group"].duplicated().sum())})
    rows = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for family, choice in selection["selected"].items():
        experiment_id = choice["experiment_id"]
        run_dir = prepared["work_dir"] / "checkpoints" / experiment_id
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        spec = checkpoint["config"]
        tokenizer = None
        if family == "rnn":
            model = RNNClassifier(len(prepared["vocabulary"]), spec["embedding_dim"],
                                  spec["hidden_dim"], spec["dropout"], spec["bidirectional"])
        else:
            tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
            model = AutoModelForSequenceClassification.from_config(
                AutoConfig.from_pretrained(run_dir / "model_config"))
        model.load_state_dict(checkpoint["model_state"])
        if checkpoint["epoch"] != choice["epoch"]:
            raise ValueError("Selected epoch/checkpoint mismatch.")
        del checkpoint
        loader = make_loader(test, spec, prepared["vocabulary"], tokenizer)
        model.to(device)
        mixed = family == "transformer" and device.type == "cuda"
        metrics, targets, predictions = evaluate(model, loader, family, device, mixed)
        assert targets == test["label"].tolist()
        report = classification_report(targets, predictions, labels=[0, 1, 2, 3],
                                        target_names=list(LABEL_NAMES.values()),
                                        output_dict=True, zero_division=0)
        write_json(result_dir / f"{experiment_id}_report.json", report)
        pd.DataFrame(confusion_matrix(targets, predictions, labels=[0, 1, 2, 3]),
                     index=list(LABEL_NAMES.values()), columns=list(LABEL_NAMES.values())).to_csv(
                         result_dir / f"{experiment_id}_confusion_matrix.csv")
        pd.DataFrame({"source_row": test["source_row"], "label": targets,
                      "prediction": predictions, "overlaps_development": overlaps}).to_csv(
                          result_dir / f"{experiment_id}_predictions.csv", index=False)
        row = {"experiment_id": experiment_id, "test_articles": len(test),
               "test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"]}
        unseen = ~overlaps
        if unseen.any():
            row.update(nonoverlapping_articles=int(unseen.sum()),
                       nonoverlapping_accuracy=accuracy_score(np.array(targets)[unseen], np.array(predictions)[unseen]),
                       nonoverlapping_macro_f1=f1_score(np.array(targets)[unseen], np.array(predictions)[unseen],
                                                       labels=[0, 1, 2, 3], average="macro", zero_division=0))
        rows.append(row)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = pd.DataFrame(rows)
    result.to_csv(result_dir / "summary.csv", index=False)
    return result

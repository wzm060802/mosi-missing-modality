"""Fine-tune BERT's last one/two blocks for the original-split 4x7 study."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import BertModel
from transformers.models.bert.modeling_bert import BertLayer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.data import load_prepared  # noqa: E402
from mosi_mvp.evaluation import condition_summary, make_conditions, metrics  # noqa: E402
from mosi_mvp.models import build_model  # noqa: E402


DATA = ROOT / "data/processed/gated_new/cls_text_original"
FIRST = ROOT / "results/original_split_no_bert/cls_mean_7x7"
OUT = ROOT / "results/bert_finetune/last_layers_cls_4x7"
MODEL_PATH = ROOT / "data/cache/bert-base-uncased"
SEEDS = (11, 22, 33)
DEPTHS = (1, 2)
MODELS = ("gated", "text")
BATCH = 4
ACCUMULATION = 8
MAX_EPOCHS = 25
PATIENCE = 8
BERT_LR = 2e-5
HEAD_LR = 5e-4


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_data() -> dict:
    data = load_prepared(DATA)
    with np.load(DATA / "bert_tokens.npz", allow_pickle=False) as tokens:
        for split, size in (("train", 1284), ("valid", 229), ("test", 686)):
            assert len(data[f"{split}_y"]) == size
            np.testing.assert_array_equal(data[f"{split}_id"], tokens[f"{split}_id"])
            for name in ("input_ids", "attention_mask", "token_type_ids"):
                data[f"{split}_{name}"] = tokens[f"{split}_{name}"]
            assert data[f"{split}_input_ids"].shape == (size, 50)
            assert (data[f"{split}_input_ids"][:, 0] == 101).all(), "Expected [CLS] at position 0"
    with np.load(FIRST / "test_masks.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(data["test_id"], previous["id"])
        expected = make_conditions(686, 2026, (0.1, 0.3, 0.5))
        assert set(previous.files) == {"id", *expected}
        for name, mask in expected.items():
            np.testing.assert_array_equal(previous[name], mask)
    return data


@torch.no_grad()
def cache_prefixes(bert: BertModel, data: dict, device: torch.device) -> dict[int, dict[str, torch.Tensor]]:
    """Cache eval-mode outputs after blocks 0..9 and 0..10, for both depths."""
    bert.eval()
    cached = {depth: {} for depth in DEPTHS}
    for split in ("train", "valid", "test"):
        ids = torch.as_tensor(data[f"{split}_input_ids"])
        masks = torch.as_tensor(data[f"{split}_attention_mask"])
        types = torch.as_tensor(data[f"{split}_token_type_ids"])
        arrays = {depth: torch.empty((len(ids), 50, 768), dtype=torch.float32) for depth in DEPTHS}
        started = time.perf_counter()
        for start in range(0, len(ids), BATCH):
            end = min(start + BATCH, len(ids))
            input_ids = ids[start:end].to(device)
            attention_mask = masks[start:end].to(device)
            token_type_ids = types[start:end].to(device)
            hidden = bert.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
            extended = bert.get_extended_attention_mask(attention_mask, input_ids.shape, device=device)
            for index, layer in enumerate(bert.encoder.layer[:11]):
                hidden = layer(hidden, attention_mask=extended)[0]
                if index == 9:
                    arrays[2][start:end] = hidden.float().cpu()
                if index == 10:
                    arrays[1][start:end] = hidden.float().cpu()
        for depth in DEPTHS:
            cached[depth][split] = arrays[depth]
        print(f"Cached frozen BERT prefixes: {split}={len(ids)} in {time.perf_counter()-started:.1f}s", flush=True)
    return cached


class LastLayersRegressor(nn.Module):
    def __init__(self, bert_config, pretrained_states: list[dict], name: str):
        super().__init__()
        self.last_layers = nn.ModuleList([BertLayer(bert_config) for _ in pretrained_states])
        for layer, state in zip(self.last_layers, pretrained_states, strict=True):
            layer.load_state_dict(state)
        self.regressor = build_model(name, {"text": 768, "audio": 5, "vision": 20}, 64, 0.5)
        self.name = name

    def forward(
        self,
        prefix: torch.Tensor,
        attention_mask: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
        available: torch.Tensor,
    ) -> torch.Tensor:
        extended = (1.0 - attention_mask[:, None, None, :].to(prefix.dtype)) * torch.finfo(prefix.dtype).min
        hidden = prefix
        for layer in self.last_layers:
            hidden = layer(hidden, attention_mask=extended)[0]
        # First row is the [CLS] representation; audio/vision are masked means.
        return self.regressor({"text": hidden[:, 0, :], "audio": audio, "vision": vision}, available)


def predict(
    model: LastLayersRegressor,
    cache: torch.Tensor,
    data: dict,
    split: str,
    mask: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    attention = torch.as_tensor(data[f"{split}_attention_mask"])
    audio = torch.as_tensor(data[f"{split}_audio"])
    vision = torch.as_tensor(data[f"{split}_vision"])
    availability = torch.as_tensor(mask)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(attention), BATCH):
            end = min(start + BATCH, len(attention))
            output = model(
                cache[start:end].to(device), attention[start:end].to(device),
                audio[start:end].to(device), vision[start:end].to(device),
                availability[start:end].to(device),
            )
            chunks.append(output.float().cpu().numpy())
    return np.concatenate(chunks)


def train_one(
    depth: int,
    name: str,
    seed: int,
    config,
    states: list[dict],
    cache: dict[str, torch.Tensor],
    data: dict,
    out: Path,
    device: torch.device,
) -> dict:
    set_seed(seed)
    model = LastLayersRegressor(config, states, name).to(device)
    model.regressor.set_prior(float(np.median(data["train_y"])))
    optimizer = torch.optim.AdamW([
        {"params": list(model.last_layers.parameters()), "lr": BERT_LR, "weight_decay": 0.01},
        {"params": [p for key, p in model.regressor.named_parameters() if key != "prior"], "lr": HEAD_LR, "weight_decay": 0.001},
        {"params": [model.regressor.prior], "lr": HEAD_LR, "weight_decay": 0.0},
    ])
    train_y = torch.as_tensor(data["train_y"])
    train_attention = torch.as_tensor(data["train_attention_mask"])
    train_audio = torch.as_tensor(data["train_audio"])
    train_vision = torch.as_tensor(data["train_vision"])
    generator = torch.Generator().manual_seed(seed + 1000)
    best, best_epoch, stale = float("inf"), 0, 0
    history = []
    started = time.perf_counter()
    key = f"bert_last{depth}_{name}"
    checkpoint = out / "checkpoints" / f"{key}_{seed}.pt"
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train_y), generator=generator)
        total_loss = 0.0
        for group in order.split(BATCH * ACCUMULATION):
            optimizer.zero_grad(set_to_none=True)
            for indices in group.split(BATCH):
                availability = torch.ones((len(indices), 3), dtype=torch.bool)
                if name == "gated":
                    probability = torch.rand((len(indices), 1), generator=generator) * 0.7
                    availability = torch.rand((len(indices), 3), generator=generator) >= probability
                    restore = torch.rand((len(indices),), generator=generator) < 0.5
                    availability[restore] = True
                output = model(
                    cache["train"][indices].to(device), train_attention[indices].to(device),
                    train_audio[indices].to(device), train_vision[indices].to(device),
                    availability.to(device),
                )
                loss = nn.functional.l1_loss(output, train_y[indices].to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss: {key} seed={seed} epoch={epoch}")
                (loss * (len(indices) / len(group))).backward()
                total_loss += float(loss.detach()) * len(indices)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        valid_mask = np.ones((len(data["valid_y"]), 3), dtype=bool)
        valid_prediction = predict(model, cache["valid"], data, "valid", valid_mask, device)
        valid = metrics(data["valid_y"], valid_prediction)
        train_mae = total_loss / len(train_y)
        history.append({"epoch": epoch, "train_mae": train_mae, "valid_complete_mae": valid["mae"], "valid_complete_pearson": valid["pearson"]})
        print(f"{key} seed={seed} epoch={epoch} train={train_mae:.4f} valid={valid['mae']:.4f}", flush=True)
        if valid["mae"] < best - 0.0001:
            best, best_epoch, stale = valid["mae"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "depth": depth, "name": name, "seed": seed, "best_epoch": epoch, "valid_mae": best}, checkpoint)
        else:
            stale += 1
        write_json(out / "histories" / f"{key}_{seed}.json", history)
        if stale >= PATIENCE:
            break
    record = {"depth": depth, "model": name, "seed": seed, "best_epoch": best_epoch, "valid_complete_mae": best, "epochs": epoch, "seconds": time.perf_counter() - started}
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "cpu"), default="auto")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--depths", nargs="+", type=int, choices=DEPTHS, default=DEPTHS)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        raise FileExistsError(f"Experiment output already exists: {out}")
    for folder in ("checkpoints", "histories"):
        (out / folder).mkdir(exist_ok=True)
    device = choose_device(args.device)
    torch.set_num_threads(2)
    print(f"Device: {device}; CUDA > XPU > CPU", flush=True)
    data = load_data()
    run_config = {
        "data": str(DATA), "original_split": {"train": 1284, "valid": 229, "test": 686},
        "bert_model": "bert-base-uncased", "trainable_bert_layers": {"1": [11], "2": [10, 11]},
        "frozen_bert_prefix": "eval-mode, float32 cached outputs; embeddings and layers before the last one/two",
        "text": "BERT last hidden state at [CLS] position 0; no pooler",
        "audio_vision": "masked mean of valid frames; standardized on training split",
        "heads": "independent 768/5/20 to 64 regressors; gated uses learned fusion; dropout 0.5",
        "seeds": SEEDS, "depths": args.depths, "models": args.models,
        "batch": BATCH, "gradient_accumulation": ACCUMULATION,
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "selection": "full-modality validation MAE",
        "optimizer": "AdamW", "loss": "L1", "bert_lr": BERT_LR, "head_lr": HEAD_LR,
        "bert_weight_decay": 0.01, "head_weight_decay": 0.001, "gradient_clip": 1.0,
        "gated_training_missingness": "per sample p~Uniform(0,0.7); independent modality dropout; restore all modalities with probability 0.5",
        "text_training_missingness": "none", "test_mask_seed": 2026, "test_missing_rates": [0.1, 0.3, 0.5],
        "device": str(device), "torch": torch.__version__,
    }
    write_json(out / "config.json", run_config)
    set_seed(0)
    bert = BertModel.from_pretrained(str(MODEL_PATH), add_pooling_layer=False, attn_implementation="eager").to(device)
    for parameter in bert.parameters():
        parameter.requires_grad_(False)
    states = {depth: [{k: v.cpu().clone() for k, v in layer.state_dict().items()} for layer in bert.encoder.layer[-depth:]] for depth in DEPTHS}
    bert_config = copy.deepcopy(bert.config)
    cache = cache_prefixes(bert, data, device)
    del bert
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()
    records = []
    for depth in args.depths:
        for name in args.models:
            for seed in SEEDS:
                record = train_one(depth, name, seed, bert_config, states[depth], cache[depth], data, out, device)
                records.append(record)
                write_json(out / "training.json", records)
                print(f"Selected last{depth}/{name}/seed{seed}: epoch={record['best_epoch']} valid={record['valid_complete_mae']:.4f} time={record['seconds']:.1f}s", flush=True)
    conditions = make_conditions(686, 2026, (0.1, 0.3, 0.5))
    np.savez_compressed(out / "test_masks.npz", id=data["test_id"], **conditions)
    write_json(out / "conditions.json", condition_summary(conditions))
    predictions = {"id": data["test_id"], "y": data["test_y"]}
    for depth in args.depths:
        for name in args.models:
            for seed in SEEDS:
                key = f"bert_last{depth}_{name}"
                state = torch.load(out / "checkpoints" / f"{key}_{seed}.pt", map_location="cpu", weights_only=True)
                model = LastLayersRegressor(bert_config, states[depth], name).to(device)
                model.load_state_dict(state["state_dict"])
                for condition, mask in conditions.items():
                    predictions[f"{key}__{seed}__{condition}"] = predict(model, cache[depth]["test"], data, "test", mask, device)
                del model
    np.savez_compressed(out / "test_predictions.npz", **predictions)
    print(f"Saved all four model variants and seven test conditions to {out}", flush=True)


if __name__ == "__main__":
    main()

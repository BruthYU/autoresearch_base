"""
Fixed data preparation and evaluation utilities for contact-probe autoresearch.

This file owns the task boundary: protein structure sampling, contact-label
construction, ESMC attention feature extraction, and fixed evaluation metrics.
Future experiments should import these utilities from train.py and explore only
the probe/training choices.

Usage:
    python prepare.py            # full prep under ./protein_data/full
    python prepare.py --smoke    # tiny end-to-end prep under ./protein_data/smoke
    python prepare.py --layers 0,9,19
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator


# ---------------------------------------------------------------------------
# Constants (fixed task contract)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = Path(__file__).resolve().parent
PROTEIN_DATA_DIR = AUTORESEARCH_DIR / "protein_data"

CONTACT_LIB_PATH = (
    PROJECT_ROOT
    / "esm"
    / "cookbook"
    / "INTERPRET"
    / "contact_probe"
    / "esmc_contact_prediction"
    / "contact_lib.py"
)

EXISTING_OUTPUT_ROOT = CONTACT_LIB_PATH.parent / "outputs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "checkpoints" / "biohub" / "ESMC-6B"
DEFAULT_LAYERS = (0, 9, 19, 29, 39, 49, 59, 69, 79)
DEFAULT_EVAL_IDS = ("1a3a", "5ahw", "1xcr")
PRIMARY_METRIC = "eval_long_P@L"


@dataclass
class ProteinSample:
    split: str
    pdb_id: str
    chain_id: str
    sequence: str
    length: int
    cif_path: str
    contacts_path: str


# ---------------------------------------------------------------------------
# Contact-lib loading
# ---------------------------------------------------------------------------

_CONTACT_LIB: Any | None = None


def _contact_lib() -> Any:
    """Load the existing ESMC contact-probe library by exact file path."""
    global _CONTACT_LIB
    if _CONTACT_LIB is not None:
        return _CONTACT_LIB
    if not CONTACT_LIB_PATH.exists():
        raise FileNotFoundError(f"Missing contact_lib.py: {CONTACT_LIB_PATH}")
    module_name = "_autoresearch_base_esmc_contact_lib"
    spec = importlib.util.spec_from_file_location(module_name, CONTACT_LIB_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {CONTACT_LIB_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _CONTACT_LIB = module
    return module


def _torch_load(path: Path | str, map_location: str = "cpu") -> Any:
    """Load torch files across PyTorch versions with different weights_only defaults."""
    import torch

    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# ---------------------------------------------------------------------------
# Paths and parsing
# ---------------------------------------------------------------------------


def parse_layers(raw: str | Iterable[int]) -> list[int]:
    """Parse a comma-separated layer list, or return DEFAULT_LAYERS for 'default'/'all'."""
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in {"default", "all", "*"}:
            layers = list(DEFAULT_LAYERS)
        else:
            layers = [int(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        layers = [int(x) for x in raw]
    if not layers:
        raise ValueError("At least one ESMC layer must be requested.")
    bad = [layer for layer in layers if layer < 0]
    if bad:
        raise ValueError(f"Layer ids must be non-negative, got: {bad}")
    return layers


def _normalize_proxy(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip()
    if value == "" or value.lower() in {"none", "null", "false", "off"}:
        return None
    return value


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve a data root, preferring prepared full data, then smoke data."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    for candidate in (PROTEIN_DATA_DIR / "full", PROTEIN_DATA_DIR / "smoke"):
        if (candidate / "data" / "manifests" / "train_manifest.json").exists():
            return candidate.resolve()
    return (PROTEIN_DATA_DIR / "full").resolve()


def manifest_paths(data_root: str | Path | None = None) -> tuple[Path, Path, Path]:
    root = resolve_data_root(data_root)
    manifest_dir = root / "data" / "manifests"
    return (
        manifest_dir / "train_manifest.json",
        manifest_dir / "eval_manifest.json",
        manifest_dir / "run_config.json",
    )


def _feature_dir(data_root: str | Path | None = None) -> Path:
    return resolve_data_root(data_root) / "features"


def _sample_id(sample: Any) -> str:
    return f"{sample.pdb_id}_{sample.chain_id}"


def _sample_from_dict(item: dict[str, Any]) -> ProteinSample:
    payload = dict(item)
    payload["length"] = int(payload["length"])
    return ProteinSample(**payload)


def _load_manifest(path: Path) -> list[ProteinSample]:
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")
    raw = json.loads(path.read_text())
    return [_sample_from_dict(item) for item in raw]


def _write_manifest(path: Path, samples: list[ProteinSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(sample) for sample in samples], indent=2))


def get_feature_path(sample: Any, layer: int, data_root: str | Path | None = None) -> Path:
    """Return the prepared feature path for a sample/layer pair."""
    return _feature_dir(data_root) / sample.split / f"{_sample_id(sample)}_layer_{int(layer):02d}.pt"


def _sample_to_dict(sample: Any, data_root: str | Path | None, layers: list[int]) -> dict[str, Any]:
    return {
        "split": sample.split,
        "pdb_id": sample.pdb_id,
        "chain_id": sample.chain_id,
        "sequence": sample.sequence,
        "length": sample.length,
        "cif_path": sample.cif_path,
        "contacts_path": sample.contacts_path,
        "features": {
            str(layer): str(get_feature_path(sample, layer, data_root))
            for layer in layers
        },
    }


def _copy_file(src: Path, dst: Path, overwrite: bool = False) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Source file does not exist: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0 and not overwrite:
        return
    shutil.copy2(src, dst)


def _resolve_source_file(raw_path: str, fallback: Path) -> Path:
    path = Path(raw_path)
    if path.exists():
        return path
    if fallback.exists():
        return fallback
    return path


def _select_existing_samples(
    raw_samples: list[dict[str, Any]],
    split: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    if split == "eval":
        wanted = [x.strip().lower() for x in args.eval_ids.split(",") if x.strip()]
        by_id = {str(item["pdb_id"]).lower(): item for item in raw_samples}
        missing = [pdb_id for pdb_id in wanted if pdb_id not in by_id]
        if missing:
            raise RuntimeError(f"Existing eval manifest is missing requested ids: {missing}")
        return [by_id[pdb_id] for pdb_id in wanted]

    selected = [
        item for item in raw_samples
        if args.min_length <= int(item["length"]) <= args.max_length
    ]
    selected = selected[: args.train_size]
    if len(selected) < args.train_size:
        raise RuntimeError(
            f"Existing train manifest only has {len(selected)} samples matching "
            f"length [{args.min_length}, {args.max_length}], need {args.train_size}."
        )
    return selected


def copy_existing_prepared_data(
    args: argparse.Namespace,
    layers: list[int],
) -> tuple[list[ProteinSample], list[ProteinSample]]:
    """
    Copy existing contact-probe data/features into autoresearch_base/protein_data.

    This is the default path for the demo: it avoids RCSB downloads and avoids
    re-running ESMC feature extraction, while keeping the new data directory
    self-contained and writable for autoresearch experiments.
    """
    source_root = args.source_data_root.expanduser().resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"Existing contact-probe output root not found: {source_root}")

    data_root = resolve_data_root(args.data_root)
    train_manifest_src = source_root / "data" / "manifests" / "train_manifest.json"
    eval_manifest_src = source_root / "data" / "manifests" / "eval_manifest.json"
    raw_by_split = {
        "train": json.loads(train_manifest_src.read_text()),
        "eval": json.loads(eval_manifest_src.read_text()),
    }

    out_samples: dict[str, list[ProteinSample]] = {"train": [], "eval": []}
    for split in ("train", "eval"):
        selected = _select_existing_samples(raw_by_split[split], split, args)
        for item in selected:
            pdb_id = str(item["pdb_id"]).lower()
            chain_id = str(item["chain_id"])
            sample_name = f"{pdb_id}_{chain_id}"

            src_cif = _resolve_source_file(
                item["cif_path"],
                source_root / "data" / split / "cif" / f"{pdb_id}.cif",
            )
            src_contacts = _resolve_source_file(
                item["contacts_path"],
                source_root / "data" / split / "contacts" / f"{sample_name}.npz",
            )
            dst_cif = data_root / "data" / split / "cif" / src_cif.name
            dst_contacts = data_root / "data" / split / "contacts" / src_contacts.name
            _copy_file(src_cif, dst_cif, overwrite=args.overwrite_features)
            _copy_file(src_contacts, dst_contacts, overwrite=args.overwrite_features)

            if not args.prepare_data_only:
                for layer in layers:
                    src_feature = (
                        source_root
                        / "features"
                        / split
                        / f"{sample_name}_layer_{int(layer):02d}.pt"
                    )
                    dst_feature = (
                        data_root
                        / "features"
                        / split
                        / f"{sample_name}_layer_{int(layer):02d}.pt"
                    )
                    _copy_file(src_feature, dst_feature, overwrite=args.overwrite_features)

            sample = _sample_from_dict({
                **item,
                "split": split,
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "length": int(item["length"]),
                "cif_path": str(dst_cif),
                "contacts_path": str(dst_contacts),
            })
            out_samples[split].append(sample)

    train_manifest, eval_manifest, _ = manifest_paths(data_root)
    _write_manifest(train_manifest, out_samples["train"])
    _write_manifest(eval_manifest, out_samples["eval"])
    print(
        f"[copy] copied existing data/features from {source_root} to {data_root}",
        flush=True,
    )
    return out_samples["train"], out_samples["eval"]


# ---------------------------------------------------------------------------
# One-time preparation
# ---------------------------------------------------------------------------


def prepare_samples(args: argparse.Namespace, layers: list[int]) -> tuple[list[Any], list[Any]]:
    """Download/parse protein structures and write train/eval manifests."""
    lib = _contact_lib()
    train_manifest, eval_manifest, _ = manifest_paths(args.data_root)
    if args.reuse_data and train_manifest.exists() and eval_manifest.exists():
        print(f"[data] reusing manifests from {train_manifest.parent}", flush=True)
        return lib.load_manifest(train_manifest), lib.load_manifest(eval_manifest)

    data_dir = resolve_data_root(args.data_root) / "data"
    eval_ids = [x.strip().lower() for x in args.eval_ids.split(",") if x.strip()]
    eval_samples = lib.prepare_eval_samples(
        data_dir=data_dir,
        proxy=args.proxy,
        eval_ids=eval_ids,
        min_length=1,
        max_length=max(args.max_length, 2048),
    )
    train_samples = lib.prepare_random_train_samples(
        data_dir=data_dir,
        proxy=args.proxy,
        n_samples=args.train_size,
        seed=args.seed,
        exclude_ids=eval_ids,
        min_length=args.min_length,
        max_length=args.max_length,
        max_attempts=args.max_attempts,
    )
    lib.write_manifest(train_manifest, train_samples)
    lib.write_manifest(eval_manifest, eval_samples)
    print(f"[data] wrote train/eval manifests for layers {layers}", flush=True)
    return train_samples, eval_samples


def extract_all_features(
    args: argparse.Namespace,
    samples: list[Any],
    layers: list[int],
) -> None:
    """Extract ESMC attention features for all requested samples/layers."""
    lib = _contact_lib()
    feature_dir = _feature_dir(args.data_root)
    missing = [
        (sample, layer)
        for sample in samples
        for layer in layers
        if args.overwrite_features or not get_feature_path(sample, layer, args.data_root).exists()
    ]
    if not missing:
        print(f"[features] all requested features already exist under {feature_dir}", flush=True)
        return

    print(f"[features] loading ESMC model from {args.model_dir}", flush=True)
    model, tokenizer = lib.load_esmc_model(
        project_root=args.project_root,
        model_dir=args.model_dir,
        attn_implementation=args.attn_implementation,
        device_map=args.device_map,
    )
    for idx, sample in enumerate(samples, 1):
        sample_missing = [
            layer
            for layer in layers
            if args.overwrite_features or not get_feature_path(sample, layer, args.data_root).exists()
        ]
        if not sample_missing:
            continue
        print(
            f"[features] {idx}/{len(samples)} {sample.split}:{_sample_id(sample)} "
            f"L={sample.length} layers={sample_missing}",
            flush=True,
        )
        lib.extract_features_for_sample(
            model=model,
            tokenizer=tokenizer,
            sample=sample,
            layers=layers,
            feature_dir=feature_dir,
            overwrite=args.overwrite_features,
        )
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def write_run_config(args: argparse.Namespace, layers: list[int]) -> None:
    _, _, config_path = manifest_paths(args.data_root)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    payload["layers"] = layers
    payload["primary_metric"] = PRIMARY_METRIC
    payload["contact_lib_path"] = str(CONTACT_LIB_PATH)
    config_path.write_text(json.dumps(payload, indent=2))


def write_feature_index(
    data_root: str | Path,
    train_samples: list[Any],
    eval_samples: list[Any],
    layers: list[int],
    model_dir: Path,
) -> Path:
    """Write a compact index so train.py can inspect prepared feature inventory."""
    root = resolve_data_root(data_root)
    payload = {
        "schema_version": 1,
        "task": "esmc_contact_probe",
        "primary_metric": PRIMARY_METRIC,
        "model_dir": str(model_dir),
        "layers": layers,
        "feature_shape": "[n_heads, length, length]",
        "feature_transform": "symmetrize(attention) followed by average product correction",
        "splits": {
            "train": [_sample_to_dict(sample, root, layers) for sample in train_samples],
            "eval": [_sample_to_dict(sample, root, layers) for sample in eval_samples],
        },
    }
    index_path = root / "feature_index.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(payload, indent=2))
    print(f"[features] wrote {index_path}", flush=True)
    return index_path


# ---------------------------------------------------------------------------
# Runtime utilities imported by train.py
# ---------------------------------------------------------------------------


def load_samples(split: str, data_root: str | Path | None = None) -> list[Any]:
    """Load prepared ProteinSample objects for 'train' or 'eval'."""
    if split not in {"train", "eval"}:
        raise ValueError("split must be 'train' or 'eval'")
    train_manifest, eval_manifest, _ = manifest_paths(data_root)
    path = train_manifest if split == "train" else eval_manifest
    return _load_manifest(path)


def list_available_layers(split: str | None = None, data_root: str | Path | None = None) -> list[int]:
    """List layer ids with prepared feature files."""
    root = resolve_data_root(data_root)
    feature_root = root / "features"
    if split is None:
        pattern = "*/*_layer_*.pt"
    elif split in {"train", "eval"}:
        pattern = f"{split}/*_layer_*.pt"
    else:
        raise ValueError("split must be None, 'train', or 'eval'")
    layers: set[int] = set()
    for path in feature_root.glob(pattern):
        match = re.search(r"_layer_(\d+)\.pt$", path.name)
        if match:
            layers.add(int(match.group(1)))
    if layers:
        return sorted(layers)

    _, _, config_path = manifest_paths(root)
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if "layers" in config:
            return [int(x) for x in config["layers"]]
    return []


def load_feature(sample: Any, layer: int, data_root: str | Path | None = None) -> dict[str, Any]:
    """Load one prepared feature payload."""
    path = get_feature_path(sample, layer, data_root)
    if not path.exists():
        raise FileNotFoundError(f"Missing feature file for layer {layer}: {path}")
    return _torch_load(path, map_location="cpu")


def load_contacts(sample: Any) -> Any:
    """Load the fixed Cbeta-Cbeta contact-label matrix for a sample."""
    import numpy as np

    return np.load(sample.contacts_path)["contacts"]


def build_pair_dataset(
    layer: int,
    split: str = "train",
    seed: int = 42,
    minsep: int = 3,
    neg_per_pos: int = 4,
    max_pairs_per_protein: int = 250000,
    data_root: str | Path | None = None,
) -> tuple[Any, Any]:
    """Build pairwise features/labels for one layer using the fixed task data."""
    samples = load_samples(split, data_root)
    return _contact_lib().build_training_pairs(
        samples=samples,
        feature_dir=_feature_dir(data_root),
        layer=int(layer),
        seed=seed,
        minsep=minsep,
        neg_per_pos=neg_per_pos,
        max_pairs_per_protein=max_pairs_per_protein,
    )


def iter_eval_samples(
    layer: int,
    split: str = "eval",
    data_root: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield sample, features, and contacts for fixed evaluation."""
    for sample in load_samples(split, data_root):
        payload = load_feature(sample, layer, data_root)
        yield {
            "sample": sample,
            "layer": int(layer),
            "features": payload["features"],
            "contacts": load_contacts(sample),
        }


def _extract_logits(output: Any) -> Any:
    if isinstance(output, dict):
        if "logits" in output:
            return output["logits"]
        return next(iter(output.values()))
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def predict_contact_map_from_logits_model(
    model: Any,
    features: Any,
    chunk_size: int = 262144,
    device: str | Any | None = None,
) -> Any:
    """
    Predict a symmetric contact-probability map from a logits model.

    The model receives pair features with shape [N, n_heads] and should return
    logits with shape [N] or [N, 1].
    """
    import numpy as np
    import torch

    if device is None:
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration, TypeError):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
        if hasattr(model, "to"):
            model = model.to(device)

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    heads, length, _ = features.shape
    pair_features = features.float().permute(1, 2, 0).reshape(length * length, heads)
    preds: list[Any] = []
    with torch.inference_mode():
        for start in range(0, pair_features.shape[0], chunk_size):
            xb = pair_features[start : start + chunk_size].to(device)
            logits = _extract_logits(model(xb)).squeeze(-1)
            preds.append(torch.sigmoid(logits).detach().cpu())
    matrix = torch.cat(preds, dim=0).reshape(length, length).numpy()
    if was_training and hasattr(model, "train"):
        model.train()
    return ((matrix + matrix.T) / 2.0).astype(np.float32)


def evaluate_prediction(predictions: Any, contacts: Any) -> dict[str, float]:
    """Evaluate one predicted contact map with the fixed contact-probe metrics."""
    return _contact_lib().evaluate_prediction(predictions, contacts)


def summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-protein metric rows into split-prefixed mean metrics."""
    summary: dict[str, Any] = {"num_rows": len(rows), "primary_metric_name": PRIMARY_METRIC}
    if not rows:
        summary["primary_metric"] = float("nan")
        return summary

    splits = sorted({str(row["split"]) for row in rows})
    metric_names = [
        key
        for key in rows[0]
        if key not in {"split", "pdb_id", "chain_id", "length", "layer"}
    ]
    for split in splits:
        split_rows = [row for row in rows if row["split"] == split]
        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in split_rows]
            summary[f"{split}_{metric_name}"] = sum(values) / max(len(values), 1)
    summary["primary_metric"] = summary.get(PRIMARY_METRIC, float("nan"))
    return summary


def evaluate_contact_model(
    model: Any,
    layer: int,
    split: str = "eval",
    chunk_size: int = 262144,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a logits model on the fixed contact-probe metric suite."""
    lib = _contact_lib()
    rows: list[dict[str, Any]] = []
    for item in iter_eval_samples(layer=layer, split=split, data_root=data_root):
        sample = item["sample"]
        predictions = predict_contact_map_from_logits_model(
            model=model,
            features=item["features"],
            chunk_size=chunk_size,
        )
        metrics = lib.evaluate_prediction(predictions, item["contacts"])
        rows.append(
            {
                "split": sample.split,
                "pdb_id": sample.pdb_id,
                "chain_id": sample.chain_id,
                "length": sample.length,
                "layer": int(layer),
                **metrics,
            }
        )
    summary = summarize_eval_rows(rows)
    summary["rows"] = rows
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare fixed ESMC contact-probe data/features.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--source-data-root", type=Path, default=EXISTING_OUTPUT_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    parser.add_argument("--eval-ids", default=",".join(DEFAULT_EVAL_IDS))
    parser.add_argument("--train-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-length", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-attempts", type=int, default=5000)
    parser.add_argument("--proxy", default="http://127.0.0.1:7890")
    parser.add_argument("--attn-implementation", default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--copy-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse-data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite-features", action="store_true")
    parser.add_argument("--prepare-data-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny worker validation prep.")
    return parser.parse_args()


def apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.layers = "0"
    args.eval_ids = ",".join(DEFAULT_EVAL_IDS)
    args.train_size = 2
    args.max_length = min(args.max_length, 256)
    args.max_attempts = min(args.max_attempts, 500)
    print("[smoke] using layers=0 train_size=2 eval_ids=1a3a,5ahw,1xcr max_length<=256", flush=True)


def main() -> None:
    args = parse_args()
    apply_smoke_overrides(args)

    args.project_root = args.project_root.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    args.source_data_root = args.source_data_root.expanduser().resolve()
    if args.data_root is None:
        args.data_root = PROTEIN_DATA_DIR / ("smoke" if args.smoke else "full")
    args.data_root = args.data_root.expanduser().resolve()
    args.proxy = _normalize_proxy(args.proxy)

    layers = parse_layers(args.layers)

    write_run_config(args, layers)
    print(f"[run] data root: {args.data_root}", flush=True)
    print(f"[run] layers: {layers}", flush=True)
    if args.copy_existing:
        train_samples, eval_samples = copy_existing_prepared_data(args, layers)
    else:
        lib = _contact_lib()
        lib.set_proxy_env(args.proxy)
        train_samples, eval_samples = prepare_samples(args, layers)
        if not args.prepare_data_only:
            extract_all_features(args, train_samples + eval_samples, layers)

    print(f"[data] train={len(train_samples)} eval={len(eval_samples)}", flush=True)
    write_feature_index(args.data_root, train_samples, eval_samples, layers, args.model_dir)
    print("Done! Contact-probe data is ready for train.py.", flush=True)


if __name__ == "__main__":
    main()

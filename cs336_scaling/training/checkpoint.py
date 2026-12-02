"""Checkpoint / resume for long training runs (self-study addition).

run.py saves the model and optimizer state after every eval chunk except the
last, so a preempted Modal container resumes from the latest chunk instead of
starting over. Each checkpoint lives in its own ``chunk_NNNN`` directory; its
``meta.json`` is written last, so a directory without it is incomplete and
ignored.
"""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import ml_dtypes
import numpy as np

_ARRAYS = "arrays.npz"
_META = "meta.json"


@dataclass(frozen=True)
class CheckpointMeta:
    unique_id: str  # TrainingConfig.unique_id; a checkpoint only resumes the same config
    next_chunk: int  # first eval chunk still to train
    val_losses: list[float]
    training_seconds: float  # training-loop time used so far, across attempts


def save(root: Path, tree: Any, meta: CheckpointMeta) -> None:
    """Write every array leaf of ``tree``; then drop older checkpoints."""
    directory = root / f"chunk_{meta.next_chunk:04d}"
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)

    arrays: dict[str, np.ndarray] = {}
    dtypes: list[str] = []
    for k, leaf in enumerate(jax.tree.leaves(eqx.filter(tree, eqx.is_array))):
        array = np.asarray(jax.device_get(leaf))
        dtypes.append(array.dtype.name)
        # np.save can't round-trip bfloat16, so store its raw 16 bits
        arrays[f"a{k}"] = array.view(np.uint16) if array.dtype == ml_dtypes.bfloat16 else array
    np.savez(directory / _ARRAYS, **arrays)
    (directory / _META).write_text(json.dumps(asdict(meta) | {"dtypes": dtypes}))

    for old in root.glob("chunk_*"):
        if old != directory:
            shutil.rmtree(old, ignore_errors=True)


def load(root: Path, unique_id: str, template: Any) -> tuple[Any, CheckpointMeta] | None:
    """Latest complete checkpoint for ``unique_id``, restored into ``template``.

    Restored arrays get the shapes, dtypes and shardings of ``template``'s leaves.
    Returns None when there is nothing to resume.
    """
    complete = sorted(p for p in root.glob("chunk_*") if (p / _META).exists())
    if not complete:
        return None
    directory = complete[-1]
    meta = json.loads((directory / _META).read_text())
    dtypes = meta.pop("dtypes")
    if meta["unique_id"] != unique_id:
        return None

    params, static = eqx.partition(template, eqx.is_array)
    old_leaves, treedef = jax.tree.flatten(params)
    new_leaves = []
    with np.load(directory / _ARRAYS) as stored:
        for k, (old, dtype) in enumerate(zip(old_leaves, dtypes, strict=True)):
            array = stored[f"a{k}"]
            if dtype == "bfloat16":
                array = array.view(ml_dtypes.bfloat16)
            if array.shape != old.shape or array.dtype != old.dtype:
                raise ValueError(
                    f"checkpoint leaf {k} is {array.dtype}{array.shape}, "
                    f"expected {old.dtype}{old.shape}"
                )
            new_leaves.append(
                jax.device_put(array, old.sharding) if isinstance(old, jax.Array) else array
            )
    restored = eqx.combine(jax.tree.unflatten(treedef, new_leaves), static)
    return restored, CheckpointMeta(**meta)


def clear(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)

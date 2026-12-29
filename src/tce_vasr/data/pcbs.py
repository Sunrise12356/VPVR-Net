from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from torch.utils.data import Sampler


PCBS_STRATEGY = "partial_label_context_balanced"
PCBS_CONTEXTS = (
    "tumor_sparse",
    "tumor_dense",
    "anatomy",
    "tumor_negative_case",
    "other_non_tumor",
    "unobserved",
)
DEFAULT_CONTEXT_WEIGHTS = {
    "tumor_sparse": 1.0,
    "tumor_dense": 1.0,
    "anatomy": 1.0,
    "tumor_negative_case": 1.0,
    "other_non_tumor": 1.0,
    "unobserved": 0.0,
}


@dataclass(frozen=True)
class PatchSamplingRecord:
    index: int
    path: Path
    source: str
    case_id: str
    class_weights: tuple[float, float, float]
    patch_label_voxels: tuple[int, int, int]
    case_label_voxels: tuple[int, int, int]
    context: str = ""

    @property
    def supervised_liver(self) -> bool:
        return self.class_weights[0] > 0.0

    @property
    def supervised_vessel(self) -> bool:
        return self.class_weights[1] > 0.0

    @property
    def supervised_tumor(self) -> bool:
        return self.class_weights[2] > 0.0


def pcbs_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return dict(config.get("data", {}).get("patch_sampling", {}))


def pcbs_enabled(config: Mapping[str, Any]) -> bool:
    cfg = pcbs_config(config)
    return bool(cfg.get("enabled", False)) and str(cfg.get("strategy", "")).lower() == PCBS_STRATEGY


def load_patch_sampling_records(
    patch_files: Sequence[Path],
    *,
    require_case_metadata: bool = True,
    case_metadata: Mapping[str, Sequence[int]] | None = None,
) -> list[PatchSamplingRecord]:
    records: list[PatchSamplingRecord] = []
    missing_case_metadata: list[Path] = []

    for index, path in enumerate(patch_files):
        with np.load(path, allow_pickle=False) as data:
            class_weights = tuple(float(x) for x in np.asarray(data["class_weights"]).reshape(-1))
            if len(class_weights) != 3:
                raise ValueError(f"Expected 3 class weights in {path}, got {class_weights}.")

            if "patch_label_voxels" in data:
                patch_counts = tuple(int(x) for x in np.asarray(data["patch_label_voxels"]).reshape(-1))
            else:
                label = np.asarray(data["label"])
                patch_counts = tuple(int(np.count_nonzero(label[i] > 0)) for i in range(3))

            metadata_key = f"{str(data['source'])}/{str(data['case_id'])}"
            if "case_label_voxels" in data:
                case_counts = tuple(int(x) for x in np.asarray(data["case_label_voxels"]).reshape(-1))
            elif case_metadata is not None and metadata_key in case_metadata:
                case_counts = tuple(int(x) for x in case_metadata[metadata_key])
            else:
                case_counts = (-1, -1, -1)
                missing_case_metadata.append(path)

            records.append(
                PatchSamplingRecord(
                    index=index,
                    path=path,
                    source=str(data["source"]),
                    case_id=str(data["case_id"]),
                    class_weights=class_weights,
                    patch_label_voxels=patch_counts,
                    case_label_voxels=case_counts,
                )
            )

    if missing_case_metadata and require_case_metadata:
        preview = "\n".join(str(path) for path in missing_case_metadata[:5])
        raise ValueError(
            "PCBS requires case_label_voxels metadata. Run scripts\\prepare_patch_cache.ps1 "
            "with the PCBS config to create the metadata sidecar; existing patch arrays are reused.\n"
            f"Files missing metadata:\n{preview}"
        )

    if missing_case_metadata:
        inferred: dict[tuple[str, str], list[int]] = {}
        for record in records:
            key = (record.source, record.case_id)
            counts = inferred.setdefault(key, [0, 0, 0])
            for class_index, value in enumerate(record.patch_label_voxels):
                counts[class_index] = max(counts[class_index], int(value))
        records = [
            replace(record, case_label_voxels=tuple(inferred[(record.source, record.case_id)]))
            if record.case_label_voxels[0] < 0
            else record
            for record in records
        ]
    return records


def classify_patch_records(
    records: Sequence[PatchSamplingRecord],
    *,
    sparse_tumor_quantile: float = 0.5,
) -> tuple[list[PatchSamplingRecord], dict[str, float]]:
    if not 0.0 < sparse_tumor_quantile < 1.0:
        raise ValueError("sparse_tumor_quantile must be between 0 and 1.")

    positive_counts_by_source: dict[str, list[int]] = {}
    for record in records:
        if record.supervised_tumor and record.patch_label_voxels[2] > 0:
            positive_counts_by_source.setdefault(record.source, []).append(record.patch_label_voxels[2])

    thresholds: dict[str, float] = {}
    for source in sorted({record.source for record in records}):
        values = positive_counts_by_source.get(source, [])
        thresholds[source] = float(np.quantile(values, sparse_tumor_quantile)) if values else 0.0

    classified: list[PatchSamplingRecord] = []
    for record in records:
        liver_voxels, vessel_voxels, tumor_voxels = record.patch_label_voxels
        case_tumor_voxels = record.case_label_voxels[2]

        if record.supervised_tumor and tumor_voxels > 0:
            context = "tumor_sparse" if tumor_voxels <= thresholds[record.source] else "tumor_dense"
        elif record.supervised_tumor and case_tumor_voxels == 0:
            context = "tumor_negative_case"
        elif (record.supervised_vessel and vessel_voxels > 0) or (
            record.supervised_liver and liver_voxels > 0
        ):
            context = "anatomy"
        elif record.supervised_tumor:
            context = "other_non_tumor"
        else:
            context = "unobserved"
        classified.append(replace(record, context=context))

    return classified, thresholds


class PartialLabelContextBalancedSampler(Sampler[int]):
    """Hierarchically balance data source and visible patch context per epoch."""

    def __init__(
        self,
        records: Sequence[PatchSamplingRecord],
        *,
        num_samples: int,
        seed: int,
        sparse_tumor_quantile: float = 0.5,
        source_case_power: float = 0.5,
        context_case_power: float = 0.5,
        source_weights: Mapping[str, float] | None = None,
        context_weights: Mapping[str, float] | None = None,
        replacement: bool = True,
    ) -> None:
        if not records:
            raise ValueError("PCBS requires at least one patch record.")
        if num_samples <= 0:
            raise ValueError("PCBS num_samples must be positive.")

        self.records, self.sparse_thresholds = classify_patch_records(
            records,
            sparse_tumor_quantile=sparse_tumor_quantile,
        )
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.replacement = bool(replacement)
        self.epoch = 0
        self.source_case_power = _validate_balance_power("source_case_power", source_case_power)
        self.context_case_power = _validate_balance_power("context_case_power", context_case_power)

        sources = sorted({record.source for record in self.records})
        self.source_case_counts = {
            source: len({record.case_id for record in self.records if record.source == source})
            for source in sources
        }
        self.source_weights = _tempered_weights(
            self.source_case_counts,
            power=self.source_case_power,
            modifiers=source_weights,
        )
        self.context_weights = dict(DEFAULT_CONTEXT_WEIGHTS)
        if context_weights is not None:
            self.context_weights.update({str(key): float(value) for key, value in context_weights.items()})

        self.pools: dict[tuple[str, str], list[int]] = {}
        self.case_pools: dict[tuple[str, str], dict[str, list[int]]] = {}
        for record in self.records:
            self.pools.setdefault((record.source, record.context), []).append(record.index)
            self.case_pools.setdefault((record.source, record.context), {}).setdefault(
                record.case_id,
                [],
            ).append(record.index)

        for source in sources:
            available = [
                context
                for context in PCBS_CONTEXTS
                if self.pools.get((source, context)) and self.context_weights.get(context, 0.0) > 0.0
            ]
            if not available:
                raise ValueError(
                    f"PCBS source '{source}' has no selectable contexts. "
                    "Check the cache metadata and context_weights."
                )

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterable[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        source_quotas = _allocate_quotas(self.num_samples, self.source_weights, rng)
        selected: list[int] = []

        for source, source_quota in source_quotas.items():
            available_contexts = {
                context: (
                    len(self.case_pools[(source, context)]) ** self.context_case_power
                    * self.context_weights.get(context, 0.0)
                )
                for context in PCBS_CONTEXTS
                if self.pools.get((source, context)) and self.context_weights.get(context, 0.0) > 0.0
            }
            context_quotas = _allocate_quotas(source_quota, available_contexts, rng)
            for context, context_quota in context_quotas.items():
                selected.extend(
                    _sample_case_balanced_pool(
                        self.case_pools[(source, context)],
                        context_quota,
                        rng,
                        replacement=self.replacement,
                    )
                )

        if len(selected) != self.num_samples:
            raise RuntimeError(f"PCBS produced {len(selected)} indices, expected {self.num_samples}.")
        rng.shuffle(selected)
        return iter(selected)

    def describe(self) -> dict[str, Any]:
        pool_counts = {
            f"{source}:{context}": len(indices)
            for (source, context), indices in sorted(self.pools.items())
        }
        return {
            "strategy": PCBS_STRATEGY,
            "num_samples": self.num_samples,
            "seed": self.seed,
            "replacement": self.replacement,
            "source_case_power": self.source_case_power,
            "context_case_power": self.context_case_power,
            "source_case_counts": self.source_case_counts,
            "source_weights": self.source_weights,
            "context_weights": self.context_weights,
            "sparse_tumor_threshold_voxels_by_source": self.sparse_thresholds,
            "candidate_pool_counts": pool_counts,
            "candidate_case_counts": {
                f"{source}:{context}": len(case_pools)
                for (source, context), case_pools in sorted(self.case_pools.items())
            },
        }


def _validate_balance_power(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _tempered_weights(
    case_counts: Mapping[str, int],
    *,
    power: float,
    modifiers: Mapping[str, float] | None,
) -> dict[str, float]:
    weights = {
        key: float(count) ** power
        for key, count in case_counts.items()
        if int(count) > 0
    }
    if modifiers is not None:
        weights = {
            key: value * float(modifiers.get(key, 1.0))
            for key, value in weights.items()
        }
    positive = {key: value for key, value in weights.items() if value > 0.0}
    if not positive:
        raise ValueError(f"At least one positive tempered weight is required for {case_counts}.")
    total = sum(positive.values())
    return {key: value / total for key, value in positive.items()}


def _allocate_quotas(
    total: int,
    weights: Mapping[str, float],
    rng: np.random.Generator,
) -> dict[str, int]:
    positive = {key: float(value) for key, value in weights.items() if float(value) > 0.0}
    if total <= 0:
        return {key: 0 for key in positive}
    if not positive:
        raise ValueError("Cannot allocate a positive quota without positive weights.")

    weight_sum = sum(positive.values())
    exact = {key: total * value / weight_sum for key, value in positive.items()}
    quotas = {key: int(np.floor(value)) for key, value in exact.items()}
    remainder = total - sum(quotas.values())
    tie_break = {key: float(rng.random()) for key in positive}
    order = sorted(positive, key=lambda key: (exact[key] - quotas[key], tie_break[key]), reverse=True)
    for key in order[:remainder]:
        quotas[key] += 1
    return quotas


def _sample_pool(
    pool: Sequence[int],
    count: int,
    rng: np.random.Generator,
    *,
    replacement: bool,
) -> list[int]:
    if count <= 0:
        return []
    if not pool:
        raise ValueError("Cannot sample from an empty PCBS pool.")
    if replacement:
        return [int(x) for x in rng.choice(pool, size=count, replace=True)]
    if count <= len(pool):
        return [int(x) for x in rng.choice(pool, size=count, replace=False)]

    result: list[int] = []
    while len(result) < count:
        shuffled = list(pool)
        rng.shuffle(shuffled)
        result.extend(int(x) for x in shuffled[: count - len(result)])
    return result


def _sample_case_balanced_pool(
    case_pools: Mapping[str, Sequence[int]],
    count: int,
    rng: np.random.Generator,
    *,
    replacement: bool,
) -> list[int]:
    if count <= 0:
        return []
    if not case_pools:
        raise ValueError("Cannot sample from an empty PCBS case pool.")

    case_quotas = _allocate_quotas(
        count,
        {case_id: 1.0 for case_id in sorted(case_pools)},
        rng,
    )
    selected: list[int] = []
    for case_id, case_quota in case_quotas.items():
        selected.extend(
            _sample_pool(
                case_pools[case_id],
                case_quota,
                rng,
                replacement=replacement,
            )
        )
    return selected

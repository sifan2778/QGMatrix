"""Reconstruct and validate inverse diagnostics stored in matrix artifacts.

This leaf module keeps persistence concerns out of the high-level construction
API.  It intentionally preserves the validation order and error messages of
the original loader implementation because malformed artifacts may fail more
than one invariant at once.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .additive_inverse import PedigreeAdditiveInverseDiagnostics
from .linalg import InverseResult, require_inverse_quality
from .single_step_inverse import (
    ComponentInverseDiagnostics,
    SingleStepInverseDiagnostics,
)
from .validation import normalize_ids

ArtifactDiagnostics = (
    InverseResult | PedigreeAdditiveInverseDiagnostics | SingleStepInverseDiagnostics
)


def _is_finite_nonnegative_metadata_value(value: Any) -> bool:
    """Return whether one decoded JSON value is a real non-negative scalar."""

    if isinstance(value, (bool, np.bool_, str, bytes)) or not np.isscalar(value):
        return False
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(np.isrealobj(value) and np.isfinite(normalized) and normalized >= 0.0)


def _additive_diagnostics_from_metadata(
    matrix: np.ndarray,
    metadata: Mapping[str, Any],
) -> PedigreeAdditiveInverseDiagnostics:
    """Reconstruct direct Henderson diagnostics from artifact metadata."""

    values = metadata.get("direct_diagnostics")
    if not isinstance(values, Mapping):
        raise ValueError("NPZ metadata 缺少 A inverse 的 direct_diagnostics")
    try:
        diagnostics = PedigreeAdditiveInverseDiagnostics(**values)
    except (TypeError, ValueError) as exc:
        raise ValueError("NPZ metadata 中 A inverse 的直接诊断无效") from exc
    numerical_values = (
        diagnostics.residual_frobenius,
        diagnostics.residual_max,
        diagnostics.mendelian_variance_min,
        diagnostics.mendelian_variance_max,
    )
    if diagnostics.method != "henderson":
        raise ValueError("NPZ metadata 中 A inverse 的 method 必须是 henderson")
    if (
        isinstance(diagnostics.rank, (bool, np.bool_))
        or not isinstance(diagnostics.rank, (int, np.integer))
        or diagnostics.rank != matrix.shape[0]
    ):
        raise ValueError("NPZ metadata 中 A inverse 的 rank 与矩阵维度不一致")
    if not all(
        _is_finite_nonnegative_metadata_value(value) for value in numerical_values
    ):
        raise ValueError("NPZ metadata 中 A inverse 的诊断值必须是有限非负数")
    if (
        diagnostics.mendelian_variance_min <= 0.0
        or diagnostics.mendelian_variance_min > diagnostics.mendelian_variance_max
    ):
        raise ValueError("NPZ metadata 中 A inverse 的孟德尔方差范围无效")
    max_residual = metadata.get("max_residual")
    if max_residual is not None:
        if (
            not _is_finite_nonnegative_metadata_value(max_residual)
            or float(max_residual) == 0.0
        ):
            raise ValueError("NPZ metadata 中 max_residual 必须是有限正数")
        require_inverse_quality(
            diagnostics,  # type: ignore[arg-type]
            matrix.shape[0],
            float(max_residual),
            matrix_name="A",
        )
    return diagnostics


def _single_step_diagnostics_from_metadata(
    matrix: np.ndarray,
    ids: Sequence[str],
    metadata: Mapping[str, Any],
) -> SingleStepInverseDiagnostics:
    """Reconstruct direct single-step component diagnostics."""

    values = metadata.get("component_diagnostics")
    if not isinstance(values, Mapping):
        raise ValueError("NPZ metadata 缺少 single-step component_diagnostics")
    try:
        components = tuple(
            ComponentInverseDiagnostics(**values[name])
            for name in (
                "base_inverse",
                "genomic_inverse",
                "base_subset_inverse",
            )
        )
        diagnostics = SingleStepInverseDiagnostics(
            base_inverse=components[0],
            genomic_inverse=components[1],
            base_subset_inverse=components[2],
            fallback=values["fallback"],
            fallback_used=values["fallback_used"],
            correction_frobenius=values["correction_frobenius"],
            correction_max=values["correction_max"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("NPZ metadata 中 single-step 分量诊断无效") from exc
    matrix_kind = metadata.get("matrix_kind") or metadata.get("matrix_name")
    if matrix_kind not in {"H_inverse", "H_D_inverse"}:
        raise ValueError("single-step 分量诊断只能属于 H_inverse/H_D_inverse")
    tau = metadata.get("tau")
    omega = metadata.get("omega")
    for name, value in (("tau", tau), ("omega", omega)):
        if (
            isinstance(value, (bool, np.bool_, str, bytes))
            or not np.isscalar(value)
            or not np.isrealobj(value)
            or not np.isfinite(float(value))
        ):
            raise ValueError(f"NPZ metadata 中 {name} 必须是有限实数")
    tau = float(tau)
    omega = float(omega)
    if tau == 0.0 and omega >= 1.0:
        raise ValueError("NPZ metadata 中 tau=0 要求 omega<1")
    genotyped_ids_value = metadata.get("genotyped_ids")
    if not isinstance(genotyped_ids_value, list) or not genotyped_ids_value:
        raise ValueError("NPZ metadata 中 genotyped_ids 无效")
    try:
        genotyped_ids = normalize_ids(
            genotyped_ids_value,
            matrix_name="single-step genotyped_ids",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("NPZ metadata 中 genotyped_ids 无效") from exc
    artifact_id_set = set(normalize_ids(ids, matrix_name="single-step artifact"))
    if any(value not in artifact_id_set for value in genotyped_ids):
        raise ValueError("NPZ metadata 中 genotyped_ids 不是矩阵 IDs 的子集")
    component_dimensions = (
        matrix.shape[0],
        len(genotyped_ids),
        len(genotyped_ids),
    )
    expected_unused = (
        False,
        tau == 0.0,
        omega == 0.0 and tau >= 0.0,
    )
    exact_methods = {"cholesky", "woodbury", "henderson"}
    for component, dimension, must_be_unused in zip(
        components,
        component_dimensions,
        expected_unused,
        strict=True,
    ):
        if must_be_unused:
            if component.source != "unused" or component.method != "unused":
                raise ValueError(
                    "NPZ metadata 中 single-step unused 分量与 tau/omega 不一致"
                )
            if any(
                value is not None
                for value in (
                    component.lambda_reg,
                    component.fallback_used,
                    component.rank,
                    component.residual_frobenius,
                    component.residual_max,
                )
            ):
                raise ValueError("NPZ metadata 中 unused 分量不能携带数值诊断")
            continue
        if component.source not in {"computed", "provided"}:
            raise ValueError("NPZ metadata 中已使用分量的 source 无效")
        if component.method == "provided":
            if component.source != "provided" or any(
                value is not None
                for value in (
                    component.lambda_reg,
                    component.fallback_used,
                    component.rank,
                    component.residual_frobenius,
                    component.residual_max,
                )
            ):
                raise ValueError("NPZ metadata 中 provided 分量状态不一致")
            continue
        if component.method not in exact_methods:
            raise ValueError("NPZ metadata 中 single-step 分量 method 无效")
        if component.method == "henderson":
            if component.lambda_reg not in {None, 0, 0.0}:
                raise ValueError("Henderson 分量不能带正则化")
            if component.fallback_used not in {None, False}:
                raise ValueError("Henderson 分量不能使用 pseudo-inverse")
        else:
            if (
                not _is_finite_nonnegative_metadata_value(component.lambda_reg)
                or float(component.lambda_reg) != 0.0
                or component.fallback_used is not False
            ):
                raise ValueError(
                    "NPZ metadata 中 exact single-step 分量必须是零正则真逆"
                )
        if (
            isinstance(component.rank, (bool, np.bool_))
            or not isinstance(component.rank, (int, np.integer))
            or int(component.rank) != dimension
        ):
            raise ValueError(
                "NPZ metadata 中 exact single-step 分量 rank 与对应维度不一致"
            )
        residuals = (component.residual_frobenius, component.residual_max)
        if not all(_is_finite_nonnegative_metadata_value(value) for value in residuals):
            raise ValueError("NPZ metadata 中 exact single-step 分量残差无效")
    if diagnostics.fallback is not None and diagnostics.fallback != "raise":
        raise ValueError("NPZ metadata 中 single-step fallback 状态无效")
    if not isinstance(diagnostics.fallback_used, bool):
        raise ValueError("NPZ metadata 中 single-step fallback 状态无效")
    if diagnostics.fallback_used:
        raise ValueError("NPZ metadata 中 direct single-step 不能使用 pseudo-inverse")
    correction_metrics = (
        diagnostics.correction_frobenius,
        diagnostics.correction_max,
    )
    if not all(
        _is_finite_nonnegative_metadata_value(value) for value in correction_metrics
    ):
        raise ValueError("NPZ metadata 中 single-step 修正量诊断无效")
    max_residual = metadata.get("max_residual")
    if max_residual is not None:
        if (
            not _is_finite_nonnegative_metadata_value(max_residual)
            or float(max_residual) == 0.0
        ):
            raise ValueError("NPZ metadata 中 max_residual 必须是有限正数")
        component_names = (
            "base_inverse",
            "genomic_inverse",
            "base_subset_inverse",
        )
        for component, dimension, name in zip(
            components,
            component_dimensions,
            component_names,
            strict=True,
        ):
            if component.residual_max is not None:
                require_inverse_quality(
                    component,  # type: ignore[arg-type]
                    dimension,
                    float(max_residual),
                    matrix_name=name,
                )
    return diagnostics


def _generic_diagnostics_from_metadata(
    matrix: np.ndarray,
    metadata: Mapping[str, Any],
) -> InverseResult | None:
    """Reconstruct diagnostics for generic dense inverse artifacts."""

    fields = {
        "inverse_method",
        "lambda_reg",
        "fallback",
        "fallback_used",
        "rank",
        "residual_frobenius",
        "residual_max",
    }
    present_fields = fields.intersection(metadata)
    inverse_specific_fields = fields - {"lambda_reg"}
    has_inverse_diagnostics = (
        bool(present_fields.intersection(inverse_specific_fields))
        or metadata.get("operation") == "inverse"
    )
    if has_inverse_diagnostics and present_fields != fields:
        missing_fields = ", ".join(sorted(fields - present_fields))
        raise ValueError(f"NPZ metadata 的逆矩阵诊断字段不完整: {missing_fields}")
    if not has_inverse_diagnostics:
        return None

    method = metadata["inverse_method"]
    fallback = metadata["fallback"]
    fallback_used = metadata["fallback_used"]
    if method not in {"cholesky", "woodbury", "pinv"}:
        raise ValueError("NPZ metadata 中的 inverse_method 无效")
    if fallback not in {"raise", "pinv"}:
        raise ValueError("NPZ metadata 中的 fallback 无效")
    if not isinstance(fallback_used, bool):
        raise ValueError("NPZ metadata 中的 fallback_used 必须是布尔值")
    rank_value = metadata["rank"]
    if isinstance(rank_value, (bool, np.bool_)) or not isinstance(
        rank_value,
        (int, np.integer),
    ):
        raise ValueError("NPZ metadata 中的 rank 必须是整数")
    rank = int(rank_value)
    diagnostic_values = (
        metadata["lambda_reg"],
        metadata["residual_frobenius"],
        metadata["residual_max"],
    )
    if not all(
        _is_finite_nonnegative_metadata_value(value) for value in diagnostic_values
    ):
        raise ValueError("NPZ metadata 中的逆矩阵诊断值必须是有限非负数")
    lambda_reg, residual_frobenius, residual_max = map(float, diagnostic_values)
    if not 0 <= rank <= matrix.shape[0]:
        raise ValueError("NPZ metadata 中的 rank 超出矩阵维度")
    if method in {"cholesky", "woodbury"} and rank != matrix.shape[0]:
        raise ValueError("NPZ metadata 中 exact inverse 的 rank 必须等于矩阵维度")
    if fallback_used != (method == "pinv"):
        raise ValueError("NPZ metadata 中的 inverse_method 与 fallback_used 不一致")
    if method == "pinv" and fallback != "pinv":
        raise ValueError("NPZ metadata 中的 pinv 方法与 fallback 不一致")
    diagnostics = InverseResult(
        inverse=matrix,
        method=method,
        lambda_reg=lambda_reg,
        fallback=fallback,
        fallback_used=fallback_used,
        rank=rank,
        residual_frobenius=residual_frobenius,
        residual_max=residual_max,
    )
    max_residual = metadata.get("max_residual")
    if max_residual is not None:
        if (
            not _is_finite_nonnegative_metadata_value(max_residual)
            or float(max_residual) == 0.0
        ):
            raise ValueError("NPZ metadata 中 max_residual 必须是有限正数")
        if method != "pinv":
            require_inverse_quality(
                diagnostics,
                matrix.shape[0],
                float(max_residual),
                matrix_name=str(metadata.get("matrix_kind", "matrix")),
            )
    return diagnostics


def _diagnostics_from_metadata(
    matrix: np.ndarray,
    ids: Sequence[str],
    metadata: Mapping[str, Any],
) -> ArtifactDiagnostics | None:
    """Reconstruct diagnostics written by ``RelationshipMatrix.save``."""

    diagnostics_scope = metadata.get("inverse_diagnostics_scope")
    diagnostic_type = metadata.get("diagnostic_type")
    if diagnostics_scope == "direct" and diagnostic_type == "pedigree_additive":
        return _additive_diagnostics_from_metadata(matrix, metadata)
    if diagnostics_scope == "components" and diagnostic_type == "single_step":
        return _single_step_diagnostics_from_metadata(matrix, ids, metadata)
    if diagnostics_scope in {"components", "direct"}:
        raise ValueError("NPZ metadata 中的专用 inverse diagnostic_type 无效")
    return _generic_diagnostics_from_metadata(matrix, metadata)

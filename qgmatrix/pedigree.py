"""Pedigree loading, ordering, and relationship-matrix construction."""

from __future__ import annotations

from collections import deque
from os import PathLike
from typing import Any

import numpy as np
import pandas as pd

from . import _accel
from ._logging import log

_PEDIGREE_COLUMNS = ("ID", "Sire", "Dam")
_MISSING_PARENT_VALUES = {"", "0", "-9", ".", "NA", "na", "nan", "None"}
_KNOWN_HEADER_ROWS = {
    ("id", "sire", "dam"),
    ("index", "sir", "dam"),
    ("index", "sire", "dam"),
}
_DOMINANCE_BLOCK_SIZE = 512


def load_pedigree(ped_file: str | PathLike[str]) -> pd.DataFrame:
    """Read the first three pedigree columns as ``ID``, ``Sire``, and ``Dam``.

    This retains the legacy no-header input contract and normalizes supported
    missing-parent markers to the string ``"0"``.
    """

    log(f"读取系谱文件: {ped_file}")
    frame = pd.read_csv(ped_file, sep=r"\s+", header=None, dtype=str)
    if len(frame.columns) < 3:
        frame = pd.read_csv(ped_file, sep=",", header=None, dtype=str)

    if frame.shape[1] < 3:
        raise ValueError("系谱文件必须至少包含 ID、Sire、Dam 三列。")
    if frame.empty:
        raise ValueError("系谱文件不能为空。")
    first_row = tuple(
        str(value).strip().casefold() for value in frame.iloc[0, 0:3].tolist()
    )
    if first_row in _KNOWN_HEADER_ROWS:
        raise ValueError("检测到系谱表头；当前输入必须是无表头的 ID、Sire、Dam 三列。")

    pedigree = frame.iloc[:, 0:3].copy()
    pedigree.columns = ["ID", "Sire", "Dam"]
    pedigree.fillna("0", inplace=True)

    for column in _PEDIGREE_COLUMNS:
        pedigree[column] = pedigree[column].astype(str).str.strip()
        pedigree.loc[pedigree[column].isin(_MISSING_PARENT_VALUES), column] = "0"
    return pedigree


def _normalize_pedigree(ped: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [column for column in _PEDIGREE_COLUMNS if column not in ped]
    if missing_columns:
        raise ValueError("系谱缺少必要列: " + ", ".join(missing_columns) + "。")

    normalized = ped.loc[:, _PEDIGREE_COLUMNS].copy()
    for column in _PEDIGREE_COLUMNS:
        values = normalized[column].astype(object)
        numeric_zero = values.eq(0).fillna(False)
        values = values.mask(numeric_zero, "0")
        normalized[column] = values.fillna("0").astype(str).str.strip()
        normalized.loc[normalized[column].isin(_MISSING_PARENT_VALUES), column] = "0"
    return normalized


def _validate_individual_rows(ped: pd.DataFrame) -> None:
    if ped.empty:
        raise ValueError("系谱不能为空。")
    if (ped["ID"] == "0").any():
        rows = ped.index[ped["ID"] == "0"].tolist()
        raise ValueError(f"个体 ID 不能为 0 或缺失；问题行索引: {rows[:10]}。")

    duplicate_mask = ped["ID"].duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = ped.loc[duplicate_mask, "ID"].drop_duplicates().tolist()
        raise ValueError(
            "系谱 ID 在规范化后必须唯一；重复 ID: "
            + ", ".join(repr(value) for value in duplicates[:10])
            + "。"
        )

    for parent_column in ("Sire", "Dam"):
        self_parent = ped[parent_column] == ped["ID"]
        if self_parent.any():
            individual_id = ped.loc[self_parent, "ID"].iloc[0]
            raise ValueError(
                f"个体 {individual_id!r} 不能将自身登记为 {parent_column}。"
            )


def _calculate_generations(ped: pd.DataFrame) -> dict[str, int]:
    """Assign generations by Kahn topological traversal without recursion."""

    individual_ids = ped["ID"].tolist()
    indegree = {individual_id: 0 for individual_id in individual_ids}
    children: dict[str, list[str]] = {
        individual_id: [] for individual_id in individual_ids
    }

    for row in ped.itertuples(index=False):
        parents = {row.Sire, row.Dam} - {"0"}
        indegree[row.ID] = len(parents)
        for parent in parents:
            children[parent].append(row.ID)

    generations = {individual_id: 1 for individual_id in individual_ids}
    queue = deque(
        individual_id
        for individual_id in individual_ids
        if indegree[individual_id] == 0
    )
    processed = 0
    while queue:
        parent = queue.popleft()
        processed += 1
        for child in children[parent]:
            generations[child] = max(generations[child], generations[parent] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if processed != len(individual_ids):
        involved = sorted(
            individual_id
            for individual_id, remaining in indegree.items()
            if remaining > 0
        )
        raise ValueError(
            "系谱存在亲子环，无法确定代次；涉及 ID: "
            + ", ".join(repr(value) for value in involved[:10])
            + "。"
        )
    return generations


def _validate_matrix_order(ped: pd.DataFrame) -> pd.DataFrame:
    """Normalize and require a complete parent-before-offspring pedigree."""

    normalized = _normalize_pedigree(ped)
    _validate_individual_rows(normalized)
    positions = {
        individual_id: index for index, individual_id in enumerate(normalized["ID"])
    }

    for child_index, row in enumerate(normalized.itertuples(index=False)):
        for parent_column, parent in (("Sire", row.Sire), ("Dam", row.Dam)):
            if parent == "0":
                continue
            if parent not in positions:
                raise ValueError(
                    f"个体 {row.ID!r} 的 {parent_column} {parent!r} 不在 ID 列中；"
                    "请先调用 renumber_pedigree。"
                )
            if positions[parent] >= child_index:
                raise ValueError(
                    f"个体 {row.ID!r} 的 {parent_column} {parent!r} 必须位于子代之前；"
                    "请先调用 renumber_pedigree。"
                )
    return normalized


def renumber_pedigree(ped: pd.DataFrame) -> pd.DataFrame:
    """Complete and order a pedigree so every known parent precedes its child."""

    log("正在处理系谱 (补全、重编号与排序)...")
    ped = _normalize_pedigree(ped)
    _validate_individual_rows(ped)

    all_ids = set(ped["ID"]).union(set(ped["Sire"])).union(set(ped["Dam"]))
    all_ids.discard("0")

    known_ids = set(ped["ID"])
    missing_parents = sorted(all_ids - known_ids)
    if missing_parents:
        log(f"发现 {len(missing_parents)} 个父母不在 ID 列中，正在补全...")
        missing_frame = pd.DataFrame({"ID": missing_parents, "Sire": "0", "Dam": "0"})
        ped = pd.concat([missing_frame, ped], ignore_index=True)

    generations = _calculate_generations(ped)
    ped["Generation"] = ped["ID"].map(generations)
    ped.sort_values(by=["Generation", "ID"], inplace=True)
    ped.reset_index(drop=True, inplace=True)
    log(f"补全后个体总数: {len(ped)}")
    return ped


def _tabular_recurrence(
    matrix: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    *,
    progress_name: str = "A",
) -> np.ndarray:
    """Fill ``matrix`` in place with the tabular recurrence for ordered parents.

    The native C kernel (fused contiguous row fill plus strided mirror
    write) is used when available; the NumPy reference loop below remains
    the portable fallback and the correctness baseline.
    """

    n_individuals = matrix.shape[0]
    if _accel.tabular_a(sires, dams, out=matrix):
        log(f"{progress_name} 递推完成 (native 内核)")
        return matrix

    check_points = set(np.linspace(0, n_individuals, 11).astype(int))
    for index in range(n_individuals):
        sire = sires[index]
        dam = dams[index]

        if index > 0:
            if sire != -1 and dam != -1:
                matrix[index, :index] = 0.5 * (
                    matrix[sire, :index] + matrix[dam, :index]
                )
            elif sire != -1:
                matrix[index, :index] = 0.5 * matrix[sire, :index]
            elif dam != -1:
                matrix[index, :index] = 0.5 * matrix[dam, :index]
            matrix[:index, index] = matrix[index, :index]

        inbreeding = 0.5 * matrix[sire, dam] if sire != -1 and dam != -1 else 0.0
        matrix[index, index] = 1.0 + inbreeding
        if (index + 1) in check_points:
            log(f"进度: {index + 1}/{n_individuals}")

    return matrix


def build_a_matrix_tabular(ped: pd.DataFrame) -> tuple[np.ndarray, list[Any]]:
    """Build the numerator relationship matrix with the tabular method."""

    ped = _validate_matrix_order(ped)
    n_individuals = len(ped)
    id_map = {individual_id: index for index, individual_id in enumerate(ped["ID"])}
    id_map["0"] = -1
    sires = ped["Sire"].map(id_map).values
    dams = ped["Dam"].map(id_map).values

    log(f"开始构建 A 矩阵 (大小: {n_individuals}x{n_individuals})...")
    matrix = np.zeros((n_individuals, n_individuals), dtype=np.float64)
    _tabular_recurrence(matrix, sires, dams)
    return matrix, ped["ID"].tolist()


def build_d_matrix_from_pedigree(
    pedigree_df: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    """Build the legacy non-inbred pedigree dominance approximation ``D_A``."""

    log("开始构建基于系谱的 D 矩阵 (D_A) ...")
    pedigree_df = _validate_matrix_order(pedigree_df)

    all_ids = pedigree_df["ID"].values
    id_map = {individual_id: index for index, individual_id in enumerate(all_ids)}
    id_map["0"] = -1
    n_individuals = len(all_ids)
    sires = np.array([id_map.get(sire, -1) for sire in pedigree_df["Sire"]])
    dams = np.array([id_map.get(dam, -1) for dam in pedigree_df["Dam"]])

    # The dominance kernel reads the same tabular additive matrix as
    # ``build_a_matrix_tabular``; share the single recurrence implementation
    # instead of duplicating the loop here.
    additive = np.zeros((n_individuals, n_individuals))
    _tabular_recurrence(additive, sires, dams, progress_name="D_A 内的 A")

    extended = np.zeros((n_individuals + 1, n_individuals + 1))
    extended[:n_individuals, :n_individuals] = additive
    sire_indices = sires.copy()
    sire_indices[sire_indices == -1] = n_individuals
    dam_indices = dams.copy()
    dam_indices[dam_indices == -1] = n_individuals

    log(f"正在通过矩阵运算计算 D_A (大小 {n_individuals}x{n_individuals})...")
    dominance = np.empty((n_individuals, n_individuals), dtype=np.float64)
    for start in range(0, n_individuals, _DOMINANCE_BLOCK_SIZE):
        stop = min(start + _DOMINANCE_BLOCK_SIZE, n_individuals)
        sire_block = sire_indices[start:stop]
        dam_block = dam_indices[start:stop]

        block = extended[np.ix_(sire_block, sire_indices)]
        block *= extended[np.ix_(dam_block, dam_indices)]
        crossed = extended[np.ix_(sire_block, dam_indices)]
        crossed *= extended[np.ix_(dam_block, sire_indices)]
        block += crossed
        dominance[start:stop] = 0.25 * block
    np.fill_diagonal(dominance, 1.0)
    return dominance, all_ids.tolist()


__all__ = [
    "build_a_matrix_tabular",
    "build_d_matrix_from_pedigree",
    "load_pedigree",
    "renumber_pedigree",
]

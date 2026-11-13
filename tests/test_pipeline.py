from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix.pipeline as pipeline


def test_pipeline_without_inputs_raises_before_filesystem_access(
    monkeypatch,
):
    def unexpected_exists(_path):
        raise AssertionError("no-input pipeline must return before filesystem access")

    monkeypatch.setattr(pipeline.os.path, "exists", unexpected_exists)

    with pytest.raises(ValueError, match="必须至少指定"):
        pipeline.run_matrix_pipeline()


@pytest.mark.parametrize(
    ("option", "value", "exception"),
    [
        ("tau", True, TypeError),
        ("tau", 1.0 + 2.0j, TypeError),
        ("tau", np.inf, ValueError),
        ("omega", np.nan, ValueError),
        ("bending", -0.01, ValueError),
        ("bending", "0.01", TypeError),
        ("dg_bending", -0.01, ValueError),
        ("dg_bending", np.inf, ValueError),
        ("lambda_reg", -0.01, ValueError),
        ("lambda_reg", False, TypeError),
        ("use_float32", 1, TypeError),
        ("build_de", "yes", TypeError),
    ],
)
def test_pipeline_validates_options_before_any_filesystem_or_output_access(
    monkeypatch,
    option,
    value,
    exception,
):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("invalid options must fail before filesystem access")

    monkeypatch.setattr(pipeline.os.path, "exists", unexpected)
    monkeypatch.setattr(pipeline.os, "makedirs", unexpected)
    monkeypatch.setattr(pipeline, "save_matrix", unexpected)
    monkeypatch.setattr(pipeline, "load_pedigree", unexpected)

    with pytest.raises(exception, match=option):
        pipeline.run_matrix_pipeline(
            pedigree_file="pedigree.txt",
            out_prefix="new-directory/result",
            **{option: value},
        )


def test_pipeline_with_missing_inputs_raises_before_producing_matrices(monkeypatch):
    def unexpected_save(*_args, **_kwargs):
        raise AssertionError("missing inputs must not produce matrices")

    monkeypatch.setattr(pipeline.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(pipeline, "save_matrix", unexpected_save)

    with pytest.raises(FileNotFoundError) as error:
        pipeline.run_matrix_pipeline(
            pedigree_file="missing.ped",
            bfile_prefix="missing-genotypes",
            out_prefix="result",
        )

    message = str(error.value)
    assert "missing.ped" in message
    assert "missing-genotypes.bed" in message
    assert "missing-genotypes.bim" in message
    assert "missing-genotypes.fam" in message


@pytest.mark.parametrize("missing_suffix", [".bed", ".bim", ".fam"])
def test_pipeline_rejects_incomplete_plink_sets_before_any_stage(
    monkeypatch, missing_suffix
):
    existing = {"pedigree.txt", "geno.bed", "geno.bim", "geno.fam"}
    existing.remove("geno" + missing_suffix)

    def unexpected_stage(*_args, **_kwargs):
        raise AssertionError("input validation must run before matrix construction")

    monkeypatch.setattr(pipeline.os.path, "exists", lambda path: path in existing)
    monkeypatch.setattr(pipeline, "load_pedigree", unexpected_stage)
    monkeypatch.setattr(pipeline, "build_g_matrix_vanraden", unexpected_stage)
    monkeypatch.setattr(pipeline, "save_matrix", unexpected_stage)

    with pytest.raises(FileNotFoundError) as error:
        pipeline.run_matrix_pipeline(
            pedigree_file="pedigree.txt",
            bfile_prefix="geno",
        )

    assert "geno" + missing_suffix in str(error.value)


def test_pipeline_allows_a_complete_plink_only_partial_run(monkeypatch):
    genomic = object()
    saved = []
    monkeypatch.setattr(
        pipeline.os.path,
        "exists",
        lambda path: path in {"geno.bed", "geno.bim", "geno.fam"},
    )
    monkeypatch.setattr(
        pipeline,
        "build_g_matrix_vanraden",
        lambda prefix, **kwargs: (genomic, ["animal"]),
    )
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_vitezica",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("build_de=False must skip D_G")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "save_matrix",
        lambda matrix, ids, filename, **kwargs: saved.append(
            (matrix, ids, filename, kwargs)
        ),
    )

    pipeline.run_matrix_pipeline(
        bfile_prefix="geno",
        out_prefix="partial",
        build_de=False,
    )

    assert saved == [(genomic, ["animal"], "partial_G.csv", {"matrix_name": "G"})]


@pytest.mark.parametrize("genotype_path", ["genotypes.csv", "genotypes.CSV"])
def test_pipeline_allows_csv_only_dg_run(monkeypatch, genotype_path):
    dominance = object()
    saved = []
    monkeypatch.setattr(
        pipeline.os.path,
        "exists",
        lambda path: path == genotype_path,
    )
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_vitezica",
        lambda path, **kwargs: (dominance, ["animal"]),
    )
    monkeypatch.setattr(
        pipeline,
        "save_matrix",
        lambda matrix, ids, filename, **kwargs: saved.append(
            (matrix, ids, filename, kwargs)
        ),
    )

    pipeline.run_matrix_pipeline(
        bfile_prefix=genotype_path,
        out_prefix="partial",
    )

    assert saved == [(dominance, ["animal"], "partial_DG.csv", {"matrix_name": "D_G"})]


def test_pipeline_rejects_csv_when_dg_construction_is_disabled(monkeypatch):
    def unexpected_save(*_args, **_kwargs):
        raise AssertionError("an unusable CSV input must not produce artifacts")

    monkeypatch.setattr(
        pipeline.os.path,
        "exists",
        lambda path: path == "genotypes.csv",
    )
    monkeypatch.setattr(pipeline, "save_matrix", unexpected_save)

    with pytest.raises(ValueError, match="CSV 基因型输入仅支持构建 D_G"):
        pipeline.run_matrix_pipeline(
            bfile_prefix="genotypes.csv",
            build_de=False,
        )


def test_pipeline_preserves_call_order_and_output_naming(monkeypatch):
    events = []
    pipeline_state = pipeline._PipelineState()
    values = SimpleNamespace(
        pedigree_loaded=object(),
        pedigree_ordered=object(),
        additive=object(),
        pedigree_dominance=object(),
        genomic=object(),
        genomic_dominance=object(),
        epistatic=object(),
        single_step=object(),
        single_step_dominance=object(),
        marker_statistics=object(),
    )
    additive_ids = ["ped-1", "ped-2"]
    genomic_ids = ["ped-2"]

    def path_exists(path):
        return path in {
            "pedigree.txt",
            "genotypes.bed",
            "genotypes.bim",
            "genotypes.fam",
        }

    def load_pedigree(path):
        events.append(("load_pedigree", path))
        return values.pedigree_loaded

    def renumber_pedigree(pedigree):
        assert pedigree is values.pedigree_loaded
        events.append(("renumber_pedigree",))
        return values.pedigree_ordered

    def build_additive(pedigree):
        assert pedigree is values.pedigree_ordered
        events.append(("build_a",))
        return values.additive, additive_ids

    def build_pedigree_dominance(pedigree):
        assert pedigree is values.pedigree_ordered
        assert pipeline_state.additive is None
        assert pipeline_state.genomic is None
        events.append(("build_da",))
        return values.pedigree_dominance, additive_ids

    def build_genomic(prefix, bending_val, **kwargs):
        provenance = kwargs.pop("_source_provenance")
        provenance.update(
            {
                "source_data_fingerprint": "sha256:genotype",
                "source_factor_fingerprint": "sha256:" + "a" * 64,
            }
        )
        assert kwargs == {
            "_source_capture": ("sha256:genotype", None),
            "_precomputed_statistics": values.marker_statistics,
        }
        assert pipeline_state.pedigree_dominance is None
        events.append(("build_g", prefix, bending_val))
        return values.genomic, genomic_ids

    def build_genomic_dominance(prefix, **kwargs):
        provenance = kwargs.pop("_source_provenance")
        provenance.update(
            {
                "source_data_fingerprint": "sha256:genotype",
                "source_factor_fingerprint": "sha256:" + "b" * 64,
            }
        )
        assert kwargs.pop("_source_capture") == ("sha256:genotype", None)
        assert kwargs.pop("_precomputed_statistics") is values.marker_statistics
        assert pipeline_state.additive is None
        assert pipeline_state.genomic is None
        events.append(("build_dg", prefix, kwargs))
        return values.genomic_dominance, genomic_ids

    def build_epistatic(genomic):
        assert genomic is values.genomic
        events.append(("build_e",))
        return values.epistatic

    class FakeHMatrixBuilder:
        def __init__(self, additive, ids_a, genomic, ids_g):
            assert additive is values.additive
            assert ids_a is additive_ids
            assert genomic is values.genomic
            assert ids_g is genomic_ids
            events.append(("init_h",))

        def compute(self, **kwargs):
            events.append(("compute_h", kwargs))
            return values.single_step, additive_ids

    def build_single_step_dominance(
        pedigree_dominance,
        ids_da,
        genomic_dominance,
        ids_dg,
        **kwargs,
    ):
        assert pedigree_dominance is values.pedigree_dominance
        assert ids_da is additive_ids
        assert genomic_dominance is values.genomic_dominance
        assert ids_dg is genomic_ids
        events.append(("build_hd", kwargs))
        return values.single_step_dominance, additive_ids

    def save_matrix(matrix, ids, filename, **kwargs):
        events.append(("save", matrix, ids, filename, kwargs))

    monkeypatch.setattr(pipeline.os.path, "exists", path_exists)
    monkeypatch.setattr(
        pipeline,
        "pedigree_fingerprint",
        lambda _pedigree: "sha256:pedigree",
    )
    monkeypatch.setattr(
        pipeline,
        "capture_genotype_source",
        lambda _source: ("sha256:genotype", None),
    )
    monkeypatch.setattr(
        pipeline,
        "matrix_fingerprint",
        lambda _matrix, _ids: "sha256:matrix",
    )
    monkeypatch.setattr(pipeline, "_PipelineState", lambda: pipeline_state)
    monkeypatch.setattr(
        pipeline,
        "log",
        lambda message: events.append(("log", message)),
    )
    monkeypatch.setattr(pipeline, "load_pedigree", load_pedigree)
    monkeypatch.setattr(pipeline, "renumber_pedigree", renumber_pedigree)
    monkeypatch.setattr(pipeline, "build_a_matrix_tabular", build_additive)
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_from_pedigree",
        build_pedigree_dominance,
    )
    monkeypatch.setattr(
        pipeline,
        "shared_marker_statistics",
        lambda _prefix: values.marker_statistics,
    )
    monkeypatch.setattr(pipeline, "build_g_matrix_vanraden", build_genomic)
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_vitezica",
        build_genomic_dominance,
    )
    monkeypatch.setattr(pipeline, "build_e_matrix_hadamard", build_epistatic)
    monkeypatch.setattr(pipeline, "HMatrixBuilder", FakeHMatrixBuilder)
    monkeypatch.setattr(
        pipeline,
        "build_hd_matrix",
        build_single_step_dominance,
    )
    monkeypatch.setattr(pipeline, "save_matrix", save_matrix)

    pipeline.run_matrix_pipeline(
        pedigree_file="pedigree.txt",
        bfile_prefix="genotypes",
        out_prefix="result",
        tau=1.7,
        omega=0.6,
        bending=0.03,
        use_float32=True,
        build_de=True,
        lambda_reg=0.02,
    )

    call_names = [event[0] for event in events]
    assert call_names == [
        "log",
        "load_pedigree",
        "renumber_pedigree",
        "build_a",
        "save",
        "log",
        "build_g",
        "save",
        "log",
        "build_e",
        "save",
        "log",
        "init_h",
        "compute_h",
        "save",
        "log",
        "build_da",
        "save",
        "log",
        "build_dg",
        "save",
        "log",
        "build_hd",
        "save",
    ]

    assert [event[1] for event in events if event[0] == "log"] == [
        "=== 开始构建 A 矩阵 ===",
        "=== 开始构建 G 矩阵 ===",
        "=== 开始构建 E 矩阵 (Epistatic) ===",
        "=== 开始构建 H 矩阵 ===",
        "=== 开始构建 D_A 矩阵 (基于系谱的显性矩阵) ===",
        "=== 开始构建 D_G 矩阵 (基于基因组的显性矩阵) ===",
        "=== 开始构建 H_D 矩阵 (单步法显性矩阵) ===",
    ]

    saved = [event for event in events if event[0] == "save"]
    assert [(event[1], event[2], event[3]) for event in saved] == [
        (values.additive, additive_ids, "result_A.csv"),
        (values.genomic, genomic_ids, "result_G.csv"),
        (values.epistatic, genomic_ids, "result_E.csv"),
        (values.single_step, additive_ids, "result_H.csv"),
        (values.pedigree_dominance, additive_ids, "result_DA.csv"),
        (values.genomic_dominance, genomic_ids, "result_DG.csv"),
        (values.single_step_dominance, additive_ids, "result_HD.csv"),
    ]
    assert [event[4]["matrix_name"] for event in saved] == [
        "A",
        "G",
        "E",
        "H",
        "D_A",
        "D_G",
        "H_D",
    ]
    assert next(event[2] for event in events if event[0] == "build_dg") == {
        "bending_val": 0.0
    }

    expected_numeric_arguments = {
        "tau": 1.7,
        "omega": 0.6,
        "use_float32": True,
        "lambda_reg": 0.02,
    }
    assert next(event[1] for event in events if event[0] == "compute_h") == (
        expected_numeric_arguments
    )
    assert next(event[1] for event in events if event[0] == "build_hd") == (
        expected_numeric_arguments
    )
    assert all(value is None for value in vars(pipeline_state).values()), (
        "pipeline must release dense intermediates after their final consumer"
    )


@pytest.mark.parametrize(
    ("requested_format", "expected_suffix"),
    [("csv", ".csv"), ("npy", ".npy"), ("npz", ".npz"), (".NPZ", ".npz")],
)
def test_pipeline_can_write_every_supported_format(
    monkeypatch, requested_format, expected_suffix
):
    saved = []
    pedigree = object()
    monkeypatch.setattr(pipeline.os.path, "exists", lambda path: path == "ped.txt")
    monkeypatch.setattr(
        pipeline,
        "pedigree_fingerprint",
        lambda _pedigree: "sha256:pedigree",
    )
    monkeypatch.setattr(
        pipeline,
        "matrix_fingerprint",
        lambda _matrix, _ids: "sha256:matrix",
    )
    monkeypatch.setattr(pipeline, "load_pedigree", lambda _path: pedigree)
    monkeypatch.setattr(pipeline, "renumber_pedigree", lambda value: value)
    monkeypatch.setattr(
        pipeline,
        "build_a_matrix_tabular",
        lambda _pedigree: (object(), ["a"]),
    )
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_from_pedigree",
        lambda _pedigree: (object(), ["a"]),
    )
    monkeypatch.setattr(
        pipeline,
        "save_matrix",
        lambda _matrix, _ids, filename, **kwargs: saved.append((filename, kwargs)),
    )

    pipeline.run_matrix_pipeline(
        pedigree_file="ped.txt",
        out_prefix="result",
        output_format=requested_format,
    )

    assert [(filename, options["matrix_name"]) for filename, options in saved] == [
        (f"result_A{expected_suffix}", "A"),
        (f"result_DA{expected_suffix}", "D_A"),
    ]
    if expected_suffix == ".npz":
        assert saved[0][1]["metadata"] == {
            "method": "tabular",
            "definition_policy": pipeline.matrix_definition_policy("A"),
            "source_data_fingerprint": "sha256:pedigree",
            "provenance_status": pipeline.VERIFIED_PROVENANCE_STATUS,
            "matrix_fingerprint": "sha256:matrix",
        }
        assert saved[1][1]["metadata"] == {
            "method": "pedigree_dominance",
            "definition_policy": pipeline.matrix_definition_policy("D_A"),
            "source_data_fingerprint": "sha256:pedigree",
            "provenance_status": pipeline.VERIFIED_PROVENANCE_STATUS,
            "matrix_fingerprint": "sha256:matrix",
        }
    else:
        assert all("metadata" not in options for _, options in saved)


@pytest.mark.parametrize(
    ("output_format", "exception"),
    [("txt", ValueError), (None, TypeError)],
)
def test_pipeline_rejects_unsupported_output_formats(output_format, exception):
    with pytest.raises(exception, match="output_format"):
        pipeline.run_matrix_pipeline(
            pedigree_file="ped.txt",
            output_format=output_format,
        )


def test_pipeline_npz_records_parameters_and_composed_sources(monkeypatch):
    matrix = object()
    saved_metadata = {}

    def build_genomic(_prefix, **kwargs):
        kwargs["_source_provenance"].update(
            {
                "source_data_fingerprint": "sha256:genotype",
                "source_factor_fingerprint": "sha256:" + "a" * 64,
            }
        )
        return matrix, ["a"]

    def build_genomic_dominance(_prefix, **kwargs):
        kwargs["_source_provenance"].update(
            {
                "source_data_fingerprint": "sha256:genotype",
                "source_factor_fingerprint": "sha256:" + "b" * 64,
            }
        )
        return matrix, ["a"]

    monkeypatch.setattr(pipeline.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(
        pipeline,
        "pedigree_fingerprint",
        lambda _pedigree: "sha256:pedigree",
    )
    monkeypatch.setattr(
        pipeline,
        "shared_marker_statistics",
        lambda _prefix: None,
    )
    monkeypatch.setattr(
        pipeline,
        "capture_genotype_source",
        lambda _source: ("sha256:genotype", None),
    )
    monkeypatch.setattr(
        pipeline,
        "matrix_fingerprint",
        lambda _matrix, _ids: "sha256:matrix",
    )
    monkeypatch.setattr(pipeline, "load_pedigree", lambda _path: object())
    monkeypatch.setattr(pipeline, "renumber_pedigree", lambda value: value)
    monkeypatch.setattr(
        pipeline, "build_a_matrix_tabular", lambda _pedigree: (matrix, ["a"])
    )
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_from_pedigree",
        lambda _pedigree: (matrix, ["a"]),
    )
    monkeypatch.setattr(
        pipeline,
        "build_g_matrix_vanraden",
        build_genomic,
    )
    monkeypatch.setattr(
        pipeline,
        "build_d_matrix_vitezica",
        build_genomic_dominance,
    )
    monkeypatch.setattr(pipeline, "build_e_matrix_hadamard", lambda value: value)

    class Builder:
        def __init__(self, *_args):
            pass

        def compute(self, **_kwargs):
            return matrix, ["a"]

    monkeypatch.setattr(pipeline, "HMatrixBuilder", Builder)
    monkeypatch.setattr(
        pipeline,
        "build_hd_matrix",
        lambda *_args, **_kwargs: (matrix, ["a"]),
    )
    monkeypatch.setattr(
        pipeline,
        "save_matrix",
        lambda _matrix, _ids, _path, **kwargs: saved_metadata.__setitem__(
            kwargs["matrix_name"], kwargs["metadata"]
        ),
    )

    pipeline.run_matrix_pipeline(
        pedigree_file="ped.txt",
        bfile_prefix="geno",
        out_prefix="matrix",
        bending=0.03,
        dg_bending=0.004,
        tau=1.2,
        omega=0.8,
        lambda_reg=0.001,
        output_format="npz",
    )

    assert saved_metadata["G"]["bending_val"] == 0.03
    assert saved_metadata["D_G"]["bending_val"] == 0.004
    assert saved_metadata["E"]["sources"]["G"]["metadata"]["bending_val"] == 0.03
    assert saved_metadata["H"]["tau"] == 1.2
    assert saved_metadata["H"]["sources"]["G"]["metadata"]["bending_val"] == 0.03
    assert saved_metadata["H_D"]["sources"]["D_G"]["metadata"]["bending_val"] == 0.004
    assert saved_metadata["H"]["sources"]["A"]["provenance_verified"] is True
    assert saved_metadata["H"]["sources"]["G"]["provenance_verified"] is True
    assert (
        saved_metadata["H"]["sources"]["G"]["metadata"]["source_factor_fingerprint"]
        == "sha256:" + "a" * 64
    )
    assert saved_metadata["H_D"]["sources"]["D_A"]["provenance_verified"] is True
    assert saved_metadata["H_D"]["sources"]["D_G"]["provenance_verified"] is True
    assert (
        saved_metadata["H_D"]["sources"]["D_G"]["metadata"]["source_factor_fingerprint"]
        == "sha256:" + "b" * 64
    )

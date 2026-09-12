import re
from pathlib import Path

from qgmatrix import PRODUCT_NAME
from qgmatrix._branding import CODE_NAME, DISTRIBUTION_NAME
from qgmatrix.cli import build_parser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PRODUCT_NAME = "Quantitative Genetics Matrix Toolkit"


def _toml_table(document: str, name: str) -> str:
    match = re.search(
        rf"(?ms)^\[{re.escape(name)}\]\s*$\n(?P<body>.*?)(?=^\[|\Z)",
        document,
    )
    assert match is not None, f"missing [{name}] table"
    return match.group("body")


def _toml_string(table: str, key: str) -> str:
    match = re.search(
        rf'(?m)^{re.escape(key)}\s*=\s*"(?P<value>[^"]+)"\s*(?:#.*)?$',
        table,
    )
    assert match is not None, f"missing string key {key!r}"
    return match.group("value")


def test_public_brand_uses_the_full_product_name() -> None:
    assert PRODUCT_NAME == EXPECTED_PRODUCT_NAME
    assert DISTRIBUTION_NAME == "quantitative-genetics-matrix-toolkit"
    assert CODE_NAME == "qgmatrix"


def test_distribution_and_entry_point_use_the_canonical_names() -> None:
    document = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = _toml_table(document, "project")
    scripts = _toml_table(document, "project.scripts")
    package_finder = _toml_table(document, "tool.setuptools.packages.find")

    assert _toml_string(project, "name") == DISTRIBUTION_NAME

    version = _toml_string(project, "version")
    version_match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    assert version_match is not None, f"unsupported version format: {version!r}"
    assert tuple(map(int, version_match.groups())) >= (0, 2, 0)

    script_entries = dict(
        re.findall(
            r'(?m)^([A-Za-z0-9_.-]+)\s*=\s*"([^"]+)"\s*(?:#.*)?$',
            scripts,
        )
    )
    assert script_entries == {CODE_NAME: "qgmatrix.cli:main"}

    include_match = re.search(
        r"(?ms)^include\s*=\s*\[(?P<values>.*?)\]",
        package_finder,
    )
    assert include_match is not None, "missing package include list"
    assert re.findall(r'"([^"]+)"', include_match.group("values")) == ["qgmatrix*"]


def test_cli_help_leads_with_the_full_product_name() -> None:
    parser = build_parser()

    assert parser.prog == CODE_NAME
    assert parser.description is not None
    assert parser.description.startswith(f"{PRODUCT_NAME}:")
    assert PRODUCT_NAME in parser.format_help()


def test_canonical_source_package_exists() -> None:
    package_root = PROJECT_ROOT / CODE_NAME

    assert package_root.is_dir()
    assert (package_root / "__init__.py").is_file()

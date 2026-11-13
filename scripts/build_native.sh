#!/usr/bin/env bash
# Build the optional qgmatrix native kernels in place.
#
# The extension is intentionally NOT part of the distributed wheel: it is
# compiled on the target machine (x86-64 or aarch64/Kunpeng) with the local
# compiler so the same source auto-vectorizes for the host microarchitecture.
# Without this build every kernel transparently falls back to the NumPy
# reference implementation.
#
# Usage:
#   bash scripts/build_native.sh            # build into the qgmatrix package
#   CC=gcc-13 bash scripts/build_native.sh  # pick a specific compiler
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${repo_root}/qgmatrix/_native"
output_dir="${repo_root}/qgmatrix"

python_bin="${PYTHON:-python3}"
command -v "${python_bin}" >/dev/null 2>&1 || python_bin=python

include_dir="$("${python_bin}" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"

# -march=native lets gcc auto-vectorize for the build host (AVX2/AVX-512 on
# x86-64, NEON/SVE on aarch64).  No hand-written intrinsics anywhere, so the
# same source serves both architectures.
extra_cflags="${CFLAGS:-}"
openmp_flag="-fopenmp"
if ! echo 'int main(void){return 0;}' | "${CC:-cc}" -x c -fopenmp - -o /dev/null 2>/dev/null; then
    echo "warning: OpenMP unavailable; kernels build single-threaded" >&2
    openmp_flag=""
fi

"${CC:-cc}" -O3 -std=c99 -fPIC -shared \
    ${openmp_flag} ${extra_cflags} \
    -march=native \
    -I "${include_dir}" \
    "${source_dir}/native_core.c" \
    -o "${output_dir}/_native_core$( \
        "${python_bin}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

echo "built: ${output_dir}/_native_core"
"${python_bin}" - <<'PY'
from qgmatrix import _accel
status = _accel.native_status()
print("native_available:", status["native_available"])
assert status["native_available"], "extension built but not importable"
PY

/*
 * native_core.c - optional accelerated kernels for qgmatrix
 *
 * Pure C99 + OpenMP, no compiler-specific intrinsics: the same source builds
 * on x86-64 and aarch64 (Kunpeng) relying on compiler auto-vectorization.
 * All arrays are passed through the buffer protocol, so the module has no
 * numpy header dependency at build time.  Every kernel is a drop-in
 * replacement for a Python/NumPy reference implementation that remains the
 * portable fallback when this extension is absent.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>
#include <math.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

/* Rows above this length parallelize their vector fills across threads. */
#define TABULAR_PAR_THRESHOLD 8192

/* ------------------------------------------------------------------ */
/* Kernel 1: tabular numerator relationship matrix                     */
/* ------------------------------------------------------------------ */
/*
 * For each individual i (parents strictly before i, -1 = unknown):
 *   A[i, :i] = 0.5 * (A[s, :i] + A[d, :i])   (one/zero-parent variants)
 *   A[:i, i] = A[i, :i]                       (symmetric mirror, strided)
 *   A[i, i]   = 1 + 0.5 * A[s, d]
 * The mirror loop reads the row just written, which stays hot in cache.
 */

static void
tabular_a_kernel(double *restrict a, const int *restrict sires,
                 const int *restrict dams, int n)
{
    memset(a, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        const int s = sires[i];
        const int d = dams[i];
        double *restrict row = a + (size_t)i * (size_t)n;
        if (i > 0) {
            if (s >= 0 && d >= 0) {
                const double *restrict rs = a + (size_t)s * (size_t)n;
                const double *restrict rd = a + (size_t)d * (size_t)n;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(i >= TABULAR_PAR_THRESHOLD)
#endif
                for (int j = 0; j < i; j++)
                    row[j] = 0.5 * (rs[j] + rd[j]);
            }
            else if (s >= 0) {
                const double *restrict rs = a + (size_t)s * (size_t)n;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(i >= TABULAR_PAR_THRESHOLD)
#endif
                for (int j = 0; j < i; j++)
                    row[j] = 0.5 * rs[j];
            }
            else if (d >= 0) {
                const double *restrict rd = a + (size_t)d * (size_t)n;
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(i >= TABULAR_PAR_THRESHOLD)
#endif
                for (int j = 0; j < i; j++)
                    row[j] = 0.5 * rd[j];
            }
            else {
#if defined(_OPENMP)
                #pragma omp parallel for schedule(static) if(i >= TABULAR_PAR_THRESHOLD)
#endif
                for (int j = 0; j < i; j++)
                    row[j] = 0.0;
            }
            /* Strided column writes touch one cache line per element, so
             * adjacent j values never share a line: the loop parallelizes
             * without false sharing. */
#if defined(_OPENMP)
            #pragma omp parallel for schedule(static) if(i >= TABULAR_PAR_THRESHOLD)
#endif
            for (int j = 0; j < i; j++)
                a[(size_t)j * (size_t)n + (size_t)i] = row[j];
        }
        const double inbreeding =
            (s >= 0 && d >= 0) ? 0.5 * a[(size_t)s * (size_t)n + (size_t)d] : 0.0;
        row[i] = 1.0 + inbreeding;
    }
}

static PyObject *
native_tabular_a(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *sire_obj, *dam_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "OOO", &sire_obj, &dam_obj, &out_obj))
        return NULL;
    Py_buffer sire, dam, out;
    if (PyObject_GetBuffer(sire_obj, &sire, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dam_obj, &dam, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sire); return NULL;
    }
    if (PyObject_GetBuffer(out_obj, &out, PyBUF_WRITABLE | PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sire); PyBuffer_Release(&dam); return NULL;
    }
    const Py_ssize_t n = sire.len / (Py_ssize_t)sizeof(int);
    if (dam.len / (Py_ssize_t)sizeof(int) != n ||
        (Py_ssize_t)(out.len / sizeof(double)) != n * n) {
        PyBuffer_Release(&sire); PyBuffer_Release(&dam); PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "tabular_a buffer size mismatch");
        return NULL;
    }
    tabular_a_kernel((double *)out.buf, (const int *)sire.buf,
                     (const int *)dam.buf, (int)n);
    PyBuffer_Release(&sire); PyBuffer_Release(&dam); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ */
/* Kernel 2: Henderson A^-1 dense assembly                             */
/* ------------------------------------------------------------------ */
/*
 * Scatter (I - P)' D^-1 (I - P) for every individual, merging the two
 * -0.5 parent coefficients when sire == dam.  Mirrors the reference
 * Python implementation exactly, including duplicate-parent merging.
 */

static void
henderson_inverse_kernel(double *restrict inv, const int *restrict sires,
                         const int *restrict dams,
                         const double *restrict variances, int n)
{
    memset(inv, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        const double weight = 1.0 / variances[i];
        const int s = sires[i];
        const int d = dams[i];
        int index[3];
        double coeff[3];
        int count = 0;
        index[count] = i; coeff[count++] = 1.0;
        if (s >= 0) {
            if (s == d) {
                index[count] = s; coeff[count++] = -1.0;  /* -0.5 + -0.5 */
            }
            else {
                index[count] = s; coeff[count++] = -0.5;
                if (d >= 0) { index[count] = d; coeff[count++] = -0.5; }
            }
        }
        else if (d >= 0) {
            index[count] = d; coeff[count++] = -0.5;
        }
        for (int a = 0; a < count; a++) {
            const size_t row = (size_t)index[a] * (size_t)n;
            for (int b = a; b < count; b++) {
                const double value = weight * coeff[a] * coeff[b];
                const size_t col = (size_t)index[b];
                if (a == b) {
                    inv[row + col] += value;
                }
                else {
                    inv[row + col] += value;
                    inv[col * (size_t)n + (size_t)index[a]] += value;
                }
            }
        }
    }
}

static PyObject *
native_henderson_inverse(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *sire_obj, *dam_obj, *var_obj, *out_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &sire_obj, &dam_obj, &var_obj, &out_obj))
        return NULL;
    Py_buffer sire, dam, var, out;
    if (PyObject_GetBuffer(sire_obj, &sire, PyBUF_SIMPLE) < 0) return NULL;
    if (PyObject_GetBuffer(dam_obj, &dam, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sire); return NULL;
    }
    if (PyObject_GetBuffer(var_obj, &var, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sire); PyBuffer_Release(&dam); return NULL;
    }
    if (PyObject_GetBuffer(out_obj, &out, PyBUF_WRITABLE | PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&sire); PyBuffer_Release(&dam); PyBuffer_Release(&var);
        return NULL;
    }
    const Py_ssize_t n = sire.len / (Py_ssize_t)sizeof(int);
    if (dam.len / (Py_ssize_t)sizeof(int) != n ||
        var.len / (Py_ssize_t)sizeof(double) != n ||
        (Py_ssize_t)(out.len / sizeof(double)) != n * n) {
        PyBuffer_Release(&sire); PyBuffer_Release(&dam);
        PyBuffer_Release(&var); PyBuffer_Release(&out);
        PyErr_SetString(PyExc_ValueError, "henderson_inverse buffer size mismatch");
        return NULL;
    }
    henderson_inverse_kernel((double *)out.buf, (const int *)sire.buf,
                             (const int *)dam.buf, (const double *)var.buf,
                             (int)n);
    PyBuffer_Release(&sire); PyBuffer_Release(&dam);
    PyBuffer_Release(&var); PyBuffer_Release(&out);
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ */
/* Kernel 3: A = T D T' operator applied to a column block              */
/* ------------------------------------------------------------------ */
/*
 * Phase 1 (backward): x[parent] += 0.5 * x[i] for i descending.
 * Phase 2:          x[i, :] *= variances[i].
 * Phase 3 (forward): x[i] += 0.5 * (x[sire] + x[dam]) for i ascending.
 * Column j depends only on column j, so columns split across threads.
 */

static void
tdt_apply_kernel(double *restrict x, const int *restrict sires,
                 const int *restrict dams,
                 const double *restrict variances, int n, int m)
{
#if defined(_OPENMP)
    #pragma omp parallel
#endif
    {
#if defined(_OPENMP)
        #pragma omp for schedule(static)
#endif
        for (int column = 0; column < m; column++) {
            double *restrict col = x + column;
            for (int i = n - 1; i >= 0; i--) {
                const double half = 0.5 * col[(size_t)i * m];
                const int s = sires[i];
                const int d = dams[i];
                if (s >= 0) col[(size_t)s * m] += half;
                if (d >= 0) col[(size_t)d * m] += half;
            }
            for (int i = 0; i < n; i++)
                col[(size_t)i * m] *= variances[i];
            for (int i = 0; i < n; i++) {
                const int s = sires[i];
                const int d = dams[i];
                double value = col[(size_t)i * m];
                if (s >= 0) value += 0.5 * col[(size_t)s * m];
                if (d >= 0) value += 0.5 * col[(size_t)d * m];
                col[(size_t)i * m] = value;
            }
        }
    }
}

static PyObject *
native_tdt_operator(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *x_obj, *sire_obj, *dam_obj, *var_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &x_obj, &sire_obj, &dam_obj, &var_obj))
        return NULL;
    Py_buffer x, sire, dam, var;
    if (PyObject_GetBuffer(x_obj, &x, PyBUF_WRITABLE | PyBUF_SIMPLE) < 0)
        return NULL;
    if (PyObject_GetBuffer(sire_obj, &sire, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&x); return NULL;
    }
    if (PyObject_GetBuffer(dam_obj, &dam, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&x); PyBuffer_Release(&sire); return NULL;
    }
    if (PyObject_GetBuffer(var_obj, &var, PyBUF_SIMPLE) < 0) {
        PyBuffer_Release(&x); PyBuffer_Release(&sire); PyBuffer_Release(&dam);
        return NULL;
    }
    const Py_ssize_t n = sire.len / (Py_ssize_t)sizeof(int);
    const Py_ssize_t m = (n > 0) ? x.len / (Py_ssize_t)sizeof(double) / n : 0;
    if (dam.len / (Py_ssize_t)sizeof(int) != n ||
        var.len / (Py_ssize_t)sizeof(double) != n ||
        (Py_ssize_t)(x.len / sizeof(double)) != n * m || m < 1) {
        PyBuffer_Release(&x); PyBuffer_Release(&sire);
        PyBuffer_Release(&dam); PyBuffer_Release(&var);
        PyErr_SetString(PyExc_ValueError, "tdt_operator buffer size mismatch");
        return NULL;
    }
    tdt_apply_kernel((double *)x.buf, (const int *)sire.buf,
                     (const int *)dam.buf, (const double *)var.buf,
                     (int)n, (int)m);
    PyBuffer_Release(&x); PyBuffer_Release(&sire);
    PyBuffer_Release(&dam); PyBuffer_Release(&var);
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ */
/* Kernel 4: full-sib compressed D_A^-1 expansion                      */
/* ------------------------------------------------------------------ */
/*
 * Expand class means and within-class contrasts into the dense n-by-n
 * inverse.  members_flat lists every individual grouped by class with
 * member_offsets[k] .. member_offsets[k+1] belonging to class k.
 */

static void
fullsib_expand_kernel(
    double *restrict inverse, const double *restrict class_mean_inverse,
    const int *restrict members_flat, const int *restrict member_offsets,
    const double *restrict class_sizes,
    const double *restrict contrast_eigenvalues,
    int individual_count, int class_count)
{
    memset(inverse, 0, (size_t)individual_count * (size_t)individual_count * sizeof(double));

    for (int k = 0; k < class_count; k++) {
        const int size = (int)class_sizes[k];
        const int start = member_offsets[k];
        if (size == 1) {
            const int member = members_flat[start];
            inverse[(size_t)member * individual_count + member] =
                class_mean_inverse[(size_t)k * class_count + k] / class_sizes[k];
            continue;
        }
        const double contrast_inverse = 1.0 / contrast_eigenvalues[k];
        const double within = class_mean_inverse[(size_t)k * class_count + k]
                              / class_sizes[k] - contrast_inverse / class_sizes[k];
        for (int a = 0; a < size; a++) {
            double *restrict row =
                inverse + (size_t)members_flat[start + a] * individual_count;
            for (int b = 0; b < size; b++)
                row[members_flat[start + b]] = within;
            row[members_flat[start + a]] += contrast_inverse;
        }
    }

    for (int r = 0; r < class_count; r++) {
        const int start_r = member_offsets[r];
        const int size_r = (int)class_sizes[r];
        for (int c = r + 1; c < class_count; c++) {
            /* Averaging the two numerically equivalent entries preserves the
             * exact output symmetry of the reference implementation, and
             * sqrt(size_r * size_c) matches the reference divisor bit for
             * bit (roots[r] * roots[c] is not bit-identical to it). */
            const double mean_inverse = 0.5 * (
                class_mean_inverse[(size_t)r * class_count + c] +
                class_mean_inverse[(size_t)c * class_count + r]);
            const double value =
                mean_inverse / sqrt(class_sizes[r] * class_sizes[c]);
            const int start_c = member_offsets[c];
            const int size_c = (int)class_sizes[c];
            for (int a = 0; a < size_r; a++) {
                double *restrict row =
                    inverse + (size_t)members_flat[start_r + a] * individual_count;
                const int *restrict cols = members_flat + start_c;
                for (int b = 0; b < size_c; b++)
                    row[cols[b]] = value;
            }
            for (int b = 0; b < size_c; b++) {
                double *restrict col =
                    inverse + (size_t)members_flat[start_c + b] * individual_count;
                const int *restrict rows = members_flat + start_r;
                for (int a = 0; a < size_r; a++)
                    col[rows[a]] = value;
            }
        }
    }
}

static PyObject *
native_fullsib_expand(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *inv_obj, *cmi_obj, *members_obj, *offsets_obj, *sizes_obj;
    PyObject *contrast_obj;
    int individual_count, class_count;
    if (!PyArg_ParseTuple(args, "OOOOOOii",
                          &inv_obj, &cmi_obj, &members_obj, &offsets_obj,
                          &sizes_obj, &contrast_obj,
                          &individual_count, &class_count))
        return NULL;
    Py_buffer inv, cmi, members, offsets, sizes, contrast;
    if (PyObject_GetBuffer(inv_obj, &inv, PyBUF_WRITABLE | PyBUF_SIMPLE) < 0)
        return NULL;
#define GET_BUFFER_OR_RETURN(name, obj)                                    \
    if (PyObject_GetBuffer(obj, &name, PyBUF_SIMPLE) < 0) {                \
        PyBuffer_Release(&inv);                                            \
        return NULL;                                                       \
    }
    GET_BUFFER_OR_RETURN(cmi, cmi_obj)
    GET_BUFFER_OR_RETURN(members, members_obj)
    GET_BUFFER_OR_RETURN(offsets, offsets_obj)
    GET_BUFFER_OR_RETURN(sizes, sizes_obj)
    GET_BUFFER_OR_RETURN(contrast, contrast_obj)
#undef GET_BUFFER_OR_RETURN
    if ((Py_ssize_t)(cmi.len / sizeof(double)) != (Py_ssize_t)class_count * class_count ||
        (Py_ssize_t)(offsets.len / sizeof(int)) != class_count + 1 ||
        (Py_ssize_t)(sizes.len / sizeof(double)) != class_count ||
        (Py_ssize_t)(contrast.len / sizeof(double)) != class_count ||
        (Py_ssize_t)(inv.len / sizeof(double)) !=
            (Py_ssize_t)individual_count * individual_count) {
        PyBuffer_Release(&inv); PyBuffer_Release(&cmi);
        PyBuffer_Release(&members); PyBuffer_Release(&offsets);
        PyBuffer_Release(&sizes); PyBuffer_Release(&contrast);
        PyErr_SetString(PyExc_ValueError, "fullsib_expand buffer size mismatch");
        return NULL;
    }
    fullsib_expand_kernel(
        (double *)inv.buf, (const double *)cmi.buf,
        (const int *)members.buf, (const int *)offsets.buf,
        (const double *)sizes.buf,
        (const double *)contrast.buf,
        individual_count, class_count);
    PyBuffer_Release(&inv); PyBuffer_Release(&cmi);
    PyBuffer_Release(&members); PyBuffer_Release(&offsets);
    PyBuffer_Release(&sizes); PyBuffer_Release(&contrast);
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------ */
/* Kernel 5: compressed full-sib residual diagnostics                  */
/* ------------------------------------------------------------------ */
/*
 * Exact port of _compressed_residuals: Frobenius norm plus elementwise
 * maximum of the full-matrix identity residual in the orthogonal
 * class-mean / within-class contrast decomposition.
 */

static void
compressed_residuals_kernel(
    const double *restrict class_mean, const double *restrict class_mean_inverse,
    const double *restrict class_sizes, const double *restrict roots,
    const double *restrict contrast_eigenvalues, double regularization,
    int class_count, int isolated_count,
    double *restrict out_frobenius, double *restrict out_max)
{
    const size_t k = (size_t)class_count;
    /* mean_residual = (class_mean + reg*I) @ class_mean_inverse - I */
    double *restrict diagonal_residuals = (double *)PyMem_Malloc(
        (size_t)class_count * sizeof(double));
    if (diagonal_residuals == NULL) {
        *out_frobenius = NAN;
        *out_max = NAN;
        return;
    }
    double squared_frobenius = 0.0;
    double residual_max = 0.0;
    for (int row = 0; row < class_count; row++) {
        const double *restrict mean_row = class_mean + (size_t)row * k;
        for (int column = 0; column < class_count; column++) {
            double dot = 0.0;
            for (int t = 0; t < class_count; t++)
                dot += mean_row[t] * class_mean_inverse[(size_t)t * k + column];
            /* (class_mean + reg*I) @ class_mean_inverse - I
             * = reg * class_mean_inverse (on the off-diagonal) and
             * reg * class_mean_inverse[row][row] on the diagonal. */
            dot += regularization * class_mean_inverse[(size_t)row * k + column];
            if (row == column) {
                dot -= 1.0;
                diagonal_residuals[row] = dot;
            }
            squared_frobenius += dot * dot;
            if (row != column) {
                const double value = fabs(dot) / (roots[row] * roots[column]);
                if (value > residual_max) residual_max = value;
            }
        }
    }

    for (int c = 0; c < class_count; c++) {
        if (class_sizes[c] > 1.0) {
            const double error = contrast_eigenvalues[c] *
                                 (1.0 / contrast_eigenvalues[c]) - 1.0;
            squared_frobenius += (class_sizes[c] - 1.0) * error * error;
        }
    }

    const double isolated_inverse = 1.0 / (1.0 + regularization);
    const double isolated_error = (1.0 + regularization) * isolated_inverse - 1.0;
    squared_frobenius += (double)isolated_count * isolated_error * isolated_error;
    if (fabs(isolated_error) > residual_max)
        residual_max = fabs(isolated_error);

    /* Diagonal blocks combine mean and contrast entries exactly like the
     * reference implementation. */
    for (int row = 0; row < class_count; row++) {
        const double size = class_sizes[row];
        const double mean_value = diagonal_residuals[row] / size;
        if (size == 1.0) {
            if (fabs(mean_value) > residual_max)
                residual_max = fabs(mean_value);
            continue;
        }
        const double contrast = contrast_eigenvalues[row] *
                                 (1.0 / contrast_eigenvalues[row]) - 1.0;
        const double a = fabs(mean_value + contrast * (1.0 - 1.0 / size));
        const double b = fabs(mean_value - contrast / size);
        if (a > residual_max) residual_max = a;
        if (b > residual_max) residual_max = b;
    }
    PyMem_Free(diagonal_residuals);

    *out_frobenius = sqrt(squared_frobenius);
    *out_max = residual_max;
}

static PyObject *
native_compressed_residuals(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *cm_obj, *cmi_obj, *sizes_obj, *roots_obj, *contrast_obj;
    double regularization;
    int class_count, isolated_count;
    if (!PyArg_ParseTuple(args, "OOOOOdii",
                          &cm_obj, &cmi_obj, &sizes_obj, &roots_obj,
                          &contrast_obj, &regularization, &class_count,
                          &isolated_count))
        return NULL;
    Py_buffer cm, cmi, sizes, roots, contrast;
    if (PyObject_GetBuffer(cm_obj, &cm, PyBUF_SIMPLE) < 0) return NULL;
#define GET_BUFFER_OR_RELEASE2(name, obj)                                  \
    if (PyObject_GetBuffer(obj, &name, PyBUF_SIMPLE) < 0) {                \
        PyBuffer_Release(&cm);                                             \
        return NULL;                                                       \
    }
    GET_BUFFER_OR_RELEASE2(cmi, cmi_obj)
    GET_BUFFER_OR_RELEASE2(sizes, sizes_obj)
    GET_BUFFER_OR_RELEASE2(roots, roots_obj)
    GET_BUFFER_OR_RELEASE2(contrast, contrast_obj)
#undef GET_BUFFER_OR_RELEASE2
    if ((Py_ssize_t)(cm.len / sizeof(double)) != (Py_ssize_t)class_count * class_count ||
        (Py_ssize_t)(cmi.len / sizeof(double)) != (Py_ssize_t)class_count * class_count ||
        (Py_ssize_t)(sizes.len / sizeof(double)) != class_count ||
        (Py_ssize_t)(roots.len / sizeof(double)) != class_count ||
        (Py_ssize_t)(contrast.len / sizeof(double)) != class_count) {
        PyBuffer_Release(&cm); PyBuffer_Release(&cmi);
        PyBuffer_Release(&sizes); PyBuffer_Release(&roots);
        PyBuffer_Release(&contrast);
        PyErr_SetString(PyExc_ValueError, "compressed_residuals buffer size mismatch");
        return NULL;
    }
    double frobenius, residual_max;
    compressed_residuals_kernel(
        (const double *)cm.buf, (const double *)cmi.buf,
        (const double *)sizes.buf, (const double *)roots.buf,
        (const double *)contrast.buf, regularization, class_count,
        isolated_count, &frobenius, &residual_max);
    PyBuffer_Release(&cm); PyBuffer_Release(&cmi);
    PyBuffer_Release(&sizes); PyBuffer_Release(&roots);
    PyBuffer_Release(&contrast);
    return Py_BuildValue("dd", frobenius, residual_max);
}

/* ------------------------------------------------------------------ */
/* Module setup                                                        */
/* ------------------------------------------------------------------ */

static PyMethodDef native_methods[] = {
    {"tabular_a", native_tabular_a, METH_VARARGS,
     "tabular_a(sires, dams, out) -> None.  Fill the dense numerator matrix."},
    {"henderson_inverse", native_henderson_inverse, METH_VARARGS,
     "henderson_inverse(sires, dams, variances, out) -> None."},
    {"tdt_operator", native_tdt_operator, METH_VARARGS,
     "tdt_operator(x, sires, dams, variances) -> None.  Apply A = T D T' in place."},
    {"fullsib_expand", native_fullsib_expand, METH_VARARGS,
     "fullsib_expand(...) -> None.  Expand the compressed inverse."},
    {"compressed_residuals", native_compressed_residuals, METH_VARARGS,
     "compressed_residuals(...) -> (frobenius, max)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef native_module = {
    PyModuleDef_HEAD_INIT,
    "qgmatrix._native_core",
    "Optional C99+OpenMP kernels for qgmatrix (portable NumPy fallback exists).",
    -1,
    native_methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC
PyInit__native_core(void)
{
    return PyModule_Create(&native_module);
}

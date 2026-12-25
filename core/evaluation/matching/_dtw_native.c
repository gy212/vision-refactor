/*
 * Self-contained C99 CPython extension kernel for subsequence DTW DP
 * accumulation and backtracking.
 *
 * Numerical and tie-breaking parity with pure-Python _run_subsequence_dp:
 *   - dp[0, :] = 0.0f; dp[1:, 0] = +inf (float32).
 *   - Cell update: (float)((double)cost + (double)best_prev).
 *   - Tie-breaking order: diag (0) <= up (1) <= left (2), stored in int8 prev.
 *   - End index: first minimum in dp[n, 1:] (1-based).
 *   - Backtrack while i > 0 && j > 0; start = max(1, j).
 *   - Returns (float(best_cost), start - 1, end - 1, path).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifndef INFINITY
#define INFINITY HUGE_VALF
#endif

static int
check_cancelled(PyObject *cancel_cb)
{
    if (cancel_cb == Py_None) {
        return 0;
    }
    PyObject *res = PyObject_CallNoArgs(cancel_cb);
    if (res == NULL) {
        return -1;
    }
    int is_true = PyObject_IsTrue(res);
    Py_DECREF(res);
    if (is_true < 0) {
        return -1;
    }
    if (is_true > 0) {
        PyErr_SetString(PyExc_InterruptedError, "DTW \xe8\xaf\x84\xe5\x88\x86\xe5\xb7\xb2\xe5\x8f\x96\xe6\xb6\x88");
        return -1;
    }
    return 0;
}

static void
compute_dp_rows(
    const float *cost_data,
    Py_ssize_t m,
    Py_ssize_t i_start,
    Py_ssize_t i_end,
    float **dp_prev_ptr,
    float **dp_curr_ptr,
    int8_t *prev)
{
    float *dp_prev = *dp_prev_ptr;
    float *dp_curr = *dp_curr_ptr;
    const float pos_inf = (float)INFINITY;

    for (Py_ssize_t i = i_start; i <= i_end; ++i) {
        const float *cost_row = cost_data + (size_t)(i - 1) * (size_t)m;
        int8_t *prev_row = prev + (size_t)(i - 1) * (size_t)m;
        dp_curr[0] = pos_inf;

        float left = pos_inf;
        float diag = dp_prev[0];
        for (Py_ssize_t j = 1; j <= m; ++j) {
            const float up = dp_prev[j];
            const double cost = (double)cost_row[j - 1];
            float best_prev;
            int8_t dir;

            if (diag <= up && diag <= left) {
                best_prev = diag;
                dir = 0;
            } else if (up <= left) {
                best_prev = up;
                dir = 1;
            } else {
                best_prev = left;
                dir = 2;
            }

            const float val = (float)(cost + (double)best_prev);
            dp_curr[j] = val;
            prev_row[j - 1] = dir;

            diag = up;
            left = val;
        }

        float *tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    *dp_prev_ptr = dp_prev;
    *dp_curr_ptr = dp_curr;
}

static void
select_end_and_backtrack(
    const float *dp_last,
    const int8_t *prev,
    Py_ssize_t n,
    Py_ssize_t m,
    float *out_best_cost,
    Py_ssize_t *out_start,
    Py_ssize_t *out_end,
    Py_ssize_t *path_i,
    Py_ssize_t *path_j,
    Py_ssize_t *out_path_len)
{
    Py_ssize_t end = 1;
    float best_cost = dp_last[1];
    if (!isnan(best_cost)) {
        for (Py_ssize_t j = 2; j <= m; ++j) {
            float v = dp_last[j];
            if (isnan(v)) {
                best_cost = v;
                end = j;
                break;
            }
            if (v < best_cost) {
                best_cost = v;
                end = j;
            }
        }
    }

    Py_ssize_t i = n;
    Py_ssize_t j = end;
    Py_ssize_t len = 0;
    while (i > 0 && j > 0) {
        path_i[len] = i - 1;
        path_j[len] = j - 1;
        len++;

        int8_t p = prev[(size_t)(i - 1) * (size_t)m + (size_t)(j - 1)];
        if (p == 0) {
            i--;
            j--;
        } else if (p == 1) {
            i--;
        } else {
            j--;
        }
    }

    *out_best_cost = best_cost;
    *out_start = (j > 1) ? j : 1;
    *out_end = end;
    *out_path_len = len;
}

static PyObject *
run_subsequence_dp(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *cost_obj = NULL;
    PyObject *cancel_cb = Py_None;
    Py_ssize_t block_rows = 16;

    if (!PyArg_ParseTuple(args, "O|On", &cost_obj, &cancel_cb, &block_rows)) {
        return NULL;
    }

    if (cancel_cb != Py_None && !PyCallable_Check(cancel_cb)) {
        PyErr_SetString(PyExc_TypeError, "cancel_cb must be callable or None");
        return NULL;
    }
    if (block_rows <= 0) {
        block_rows = 16;
    }

    Py_buffer view;
    if (PyObject_GetBuffer(cost_obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) {
        return NULL;
    }

    PyObject *result = NULL;
    float *dp_prev = NULL;
    float *dp_curr = NULL;
    int8_t *prev = NULL;
    Py_ssize_t *path_i = NULL;
    Py_ssize_t *path_j = NULL;

    if (view.ndim != 2) {
        PyErr_SetString(PyExc_ValueError, "local_cost must be a 2D C-contiguous float32 array");
        goto cleanup;
    }
    if (view.itemsize != (Py_ssize_t)sizeof(float) || view.format == NULL ||
        (view.format[0] != 'f' && !(view.format[0] == '@' && view.format[1] == 'f'))) {
        PyErr_SetString(PyExc_ValueError, "local_cost must have float32 dtype");
        goto cleanup;
    }

    const Py_ssize_t n = view.shape[0];
    const Py_ssize_t m = view.shape[1];
    if (n < 0 || m < 0) {
        PyErr_SetString(PyExc_ValueError, "local_cost dimensions must be non-negative");
        goto cleanup;
    }
    if (m == 0) {
        PyErr_SetString(PyExc_ValueError, "attempt to get argmin of an empty sequence");
        goto cleanup;
    }

    if (check_cancelled(cancel_cb) < 0) {
        goto cleanup;
    }

    if (n == 0) {
        PyObject *empty_path = PyList_New(0);
        if (empty_path != NULL) {
            result = Py_BuildValue("(dnnN)", 0.0, (Py_ssize_t)0, (Py_ssize_t)0, empty_path);
        }
        goto cleanup;
    }

    if ((size_t)n > SIZE_MAX / (size_t)m ||
        (size_t)(m + 1) > SIZE_MAX / sizeof(float) ||
        (size_t)(n + m) > SIZE_MAX / sizeof(Py_ssize_t)) {
        PyErr_NoMemory();
        goto cleanup;
    }

    dp_prev = (float *)malloc((size_t)(m + 1) * sizeof(float));
    dp_curr = (float *)malloc((size_t)(m + 1) * sizeof(float));
    prev = (int8_t *)malloc((size_t)n * (size_t)m * sizeof(int8_t));
    path_i = (Py_ssize_t *)malloc((size_t)(n + m) * sizeof(Py_ssize_t));
    path_j = (Py_ssize_t *)malloc((size_t)(n + m) * sizeof(Py_ssize_t));

    if (dp_prev == NULL || dp_curr == NULL || prev == NULL ||
        path_i == NULL || path_j == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    for (Py_ssize_t j = 0; j <= m; ++j) {
        dp_prev[j] = 0.0f;
    }

    const float *cost_data = (const float *)view.buf;
    float best_cost = 0.0f;
    Py_ssize_t start = 1;
    Py_ssize_t end = 1;
    Py_ssize_t path_len = 0;

    if (cancel_cb == Py_None) {
        Py_BEGIN_ALLOW_THREADS
        compute_dp_rows(cost_data, m, 1, n, &dp_prev, &dp_curr, prev);
        select_end_and_backtrack(
            dp_prev, prev, n, m, &best_cost, &start, &end, path_i, path_j, &path_len);
        Py_END_ALLOW_THREADS
    } else {
        for (Py_ssize_t i0 = 1; i0 <= n; i0 += block_rows) {
            if (check_cancelled(cancel_cb) < 0) {
                goto cleanup;
            }
            Py_ssize_t i1 = i0 + block_rows - 1;
            if (i1 > n) {
                i1 = n;
            }
            Py_BEGIN_ALLOW_THREADS
            compute_dp_rows(cost_data, m, i0, i1, &dp_prev, &dp_curr, prev);
            Py_END_ALLOW_THREADS
        }

        if (check_cancelled(cancel_cb) < 0) {
            goto cleanup;
        }

        Py_BEGIN_ALLOW_THREADS
        select_end_and_backtrack(
            dp_prev, prev, n, m, &best_cost, &start, &end, path_i, path_j, &path_len);
        Py_END_ALLOW_THREADS

        if (check_cancelled(cancel_cb) < 0) {
            goto cleanup;
        }
    }

    PyObject *path_list = PyList_New(path_len);
    if (path_list == NULL) {
        goto cleanup;
    }
    for (Py_ssize_t k = 0; k < path_len; ++k) {
        Py_ssize_t rev_idx = path_len - 1 - k;
        PyObject *pair = Py_BuildValue("(nn)", path_i[rev_idx], path_j[rev_idx]);
        if (pair == NULL) {
            Py_DECREF(path_list);
            goto cleanup;
        }
        PyList_SET_ITEM(path_list, k, pair);
    }

    result = Py_BuildValue(
        "(dnnN)",
        (double)best_cost,
        start - 1,
        end - 1,
        path_list);

cleanup:
    free(path_j);
    free(path_i);
    free(prev);
    free(dp_curr);
    free(dp_prev);
    PyBuffer_Release(&view);
    return result;
}

static PyMethodDef dtw_native_methods[] = {
    {
        "run_subsequence_dp",
        run_subsequence_dp,
        METH_VARARGS,
        "Run subsequence DTW DP accumulation and backtracking over a C-contiguous float32 matrix.",
    },
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef dtw_native_module = {
    PyModuleDef_HEAD_INIT,
    "_dtw_native",
    "C99 subsequence DTW DP kernel with GIL release and cancellation checks.",
    -1,
    dtw_native_methods,
};

PyMODINIT_FUNC
PyInit__dtw_native(void)
{
    return PyModule_Create(&dtw_native_module);
}

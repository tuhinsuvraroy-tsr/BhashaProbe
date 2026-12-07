"""Linear CKA with input validation, bias-corrected CKA and resampling tools.

Fixes for the original ``src/analysis/compute_cka.py``:
* ``linear_cka(x, y, context=None)`` accepts the ``context`` argument that the
  original ``main()`` passed (the original raised TypeError) and actually
  validates its inputs (non-finite, shape, degenerate).
* All similarity arithmetic is float64 (inputs are FP32-pooled features).

Notation: K = X Xᵀ (uncentred Gram), Kc = H K H (centred).  Linear CKA
= <Kc, Lc>_F / (||Kc||_F ||Lc||_F)  (Kornblith et al., 2019).

Bootstrap: resampling rows with multiplicities w (sentence- or
document-level) is evaluated exactly, without materialising resampled
matrices, via
  S_w(K, L) = wᵀ(K∘L)w − (2/N) Σ_a w_a (Kw)_a (Lw)_a + (wᵀKw)(wᵀLw)/N²,
  N = Σ w,
which equals <Kc', Lc'>_F of the resampled data (Kc' centred with the
weighted mean).  Tests check it against explicit resampling.

Permutation null: rows of Y are permuted relative to X (H0: no row-wise
correspondence between the two representations).  Family-wise error across
all tested (layer, pair) units is controlled with the single-step max-T
procedure on per-unit standardised statistics (Westfall & Young, 1993).
"""
from __future__ import annotations

import numpy as np

_REL_EPS = 1e-12


def _ctx(context):
    return f" ({context})" if context else ""


def validate_matrix(x, name="x", context=None):
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional [examples, features], "
                         f"got shape {x.shape}{_ctx(context)}.")
    if x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError(f"{name} needs >=2 examples and >=1 feature, got {x.shape}"
                         f"{_ctx(context)}.")
    bad = np.argwhere(~np.isfinite(x))
    if bad.size:
        r, c = (int(v) for v in bad[0])
        raise ValueError(f"{name} contains a non-finite value at example={r}, "
                         f"feature={c}: {x[r, c]!r}{_ctx(context)}.")
    return x.astype(np.float64, copy=False)


def gram(x):
    x = np.asarray(x, dtype=np.float64)
    return x @ x.T


def center_gram(k):
    k = np.asarray(k, dtype=np.float64)
    row = k.mean(axis=0, keepdims=True)
    col = k.mean(axis=1, keepdims=True)
    return k - row - col + k.mean()


def _check_degenerate(kc, k, name, context):
    scale = max(float(np.linalg.norm(k)), np.finfo(np.float64).tiny)
    if float(np.linalg.norm(kc)) <= _REL_EPS * scale:
        raise ValueError(f"Degenerate representation {name}: no variance across "
                         f"examples after centring{_ctx(context)}.")


def cka_from_centered(kc, lc):
    num = float(np.vdot(kc, lc))
    den = float(np.linalg.norm(kc) * np.linalg.norm(lc))
    return num / den


def linear_cka(x, y, context=None):
    """Linear CKA between row-aligned representations x [n, p] and y [n, q]."""
    x = validate_matrix(x, "x", context)
    y = validate_matrix(y, "y", context)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y must have the same number of examples (rows): "
                         f"{x.shape[0]} vs {y.shape[0]}{_ctx(context)}.")
    k, l = gram(x), gram(y)
    kc, lc = center_gram(k), center_gram(l)
    _check_degenerate(kc, k, "x", context)
    _check_degenerate(lc, l, "y", context)
    value = cka_from_centered(kc, lc)
    if not (-1e-9 <= value <= 1 + 1e-9):
        raise FloatingPointError(f"CKA out of range: {value}{_ctx(context)}.")
    return float(min(max(value, 0.0), 1.0))


# ----------------------------------------------------------------------------
# Bias-corrected (debiased) linear CKA, unbiased HSIC (Song et al., 2012)
# ----------------------------------------------------------------------------
def hsic_unbiased(k, l):
    n = k.shape[0]
    if n < 4:
        raise ValueError("Unbiased HSIC requires n >= 4.")
    kt = k.copy(); np.fill_diagonal(kt, 0.0)
    lt = l.copy(); np.fill_diagonal(lt, 0.0)
    term1 = float(np.vdot(kt, lt))
    term2 = float(kt.sum()) * float(lt.sum()) / ((n - 1) * (n - 2))
    term3 = 2.0 / (n - 2) * float(kt.sum(axis=0) @ lt.sum(axis=1))
    return (term1 + term2 - term3) / (n * (n - 3))


def debiased_cka_from_grams(k, l):
    hkl, hkk, hll = hsic_unbiased(k, l), hsic_unbiased(k, k), hsic_unbiased(l, l)
    if hkk <= 0 or hll <= 0:
        return float("nan")
    return hkl / np.sqrt(hkk * hll)


def debiased_cka(x, y, context=None):
    x = validate_matrix(x, "x", context)
    y = validate_matrix(y, "y", context)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y must have the same number of examples (rows){_ctx(context)}.")
    return float(debiased_cka_from_grams(gram(x), gram(y)))


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------
def bootstrap_weights(n, n_boot, rng, groups=None):
    """(n, n_boot) row multiplicities.  groups: cluster id per row (resample
    clusters with replacement, e.g. FLORES documents) or None (rows)."""
    if groups is None:
        return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).T.astype(np.float64)
    groups = np.asarray(groups)
    labels, inverse = np.unique(groups, return_inverse=True)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    counts = np.zeros((n_boot, len(labels)))
    for b in range(n_boot):
        counts[b] = np.bincount(draws[b], minlength=len(labels))
    return counts[:, inverse].T.astype(np.float64)


def weighted_hsic(k, l, w, kw=None, lw=None):
    """Batched S_w(K, L) for weight columns w (n, B).  K, L uncentred Grams."""
    kw = k @ w if kw is None else kw
    lw = l @ w if lw is None else lw
    n_tot = w.sum(axis=0)
    t1 = np.einsum("ab,ab->b", w, (k * l) @ w)
    t2 = np.einsum("ab,ab,ab->b", w, kw, lw)
    a = np.einsum("ab,ab->b", w, kw)
    c = np.einsum("ab,ab->b", w, lw)
    return t1 - 2.0 * t2 / n_tot + a * c / n_tot ** 2


def bootstrap_cka(k, l, w):
    """Linear CKA of resampled data for each weight column (exact)."""
    kw, lw = k @ w, l @ w
    s_kl = weighted_hsic(k, l, w, kw, lw)
    s_kk = weighted_hsic(k, k, w, kw, kw)
    s_ll = weighted_hsic(l, l, w, lw, lw)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s_kl / np.sqrt(s_kk * s_ll)


def percentile_interval(samples, level=0.95):
    s = np.asarray(samples, dtype=np.float64)
    s = s[np.isfinite(s)]
    a = (1 - level) / 2
    return [float(np.quantile(s, a)), float(np.quantile(s, 1 - a))]


# ----------------------------------------------------------------------------
# Permutation null
# ----------------------------------------------------------------------------
def permutation_flat_index(perm):
    n = len(perm)
    dtype = np.int32 if n * n < 2 ** 31 else np.int64
    p = perm.astype(dtype)
    return (p[:, None] * n + p[None, :]).ravel()


def permuted_cka(kc, lc, flat_index, kc_norm=None, lc_norm=None):
    """CKA after permuting rows of Y (Lc -> P Lc Pᵀ); norms are invariant."""
    kc_norm = np.linalg.norm(kc) if kc_norm is None else kc_norm
    lc_norm = np.linalg.norm(lc) if lc_norm is None else lc_norm
    return float(np.dot(kc.ravel(), lc.ravel()[flat_index]) / (kc_norm * lc_norm))


def permutation_pvalues(observed, null):
    """observed: (U,), null: (P, U).  Returns uncorrected one-sided p-values
    (H1: observed larger than null) and max-T FWER-adjusted p-values using
    statistics standardised by each unit's null mean/SD."""
    observed = np.asarray(observed, dtype=np.float64)
    null = np.asarray(null, dtype=np.float64)
    n_perm = null.shape[0]
    p_raw = (1 + (null >= observed[None, :]).sum(axis=0)) / (1 + n_perm)
    mu, sd = null.mean(axis=0), null.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.finfo(np.float64).tiny)
    z_obs = (observed - mu) / sd
    z_null_max = ((null - mu) / sd).max(axis=1)
    p_maxt = (1 + (z_null_max[:, None] >= z_obs[None, :]).sum(axis=0)) / (1 + n_perm)
    p_maxt = np.maximum(p_maxt, p_raw)
    return p_raw, p_maxt


def top_variance_share(x, k=1):
    """Share of total centred variance carried by the top-k feature dimensions
    (diagnostic for massive-activation dominance)."""
    x = np.asarray(x, dtype=np.float64)
    v = ((x - x.mean(axis=0)) ** 2).sum(axis=0)
    total = v.sum()
    return float(np.sort(v)[::-1][:k].sum() / total) if total > 0 else float("nan")

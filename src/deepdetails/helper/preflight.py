import logging
import os
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybedtools
import pyBigWig
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from scipy.stats import false_discovery_control, ttest_ind
from sklearn.svm import NuSVR

from deepdetails.par_description import PARAM_DESC

logger = logging.getLogger("Preflight Check")
# below this many signature regions per cluster, the count model's evidence is weak
_MIN_SIGNATURES_PER_CLUSTER = 50

# Count model
# cluster and background weights are fitted as log(w) within +/- this bound,
# so a weight ranges from about 1.5e-8 (effectively absent) to 6.6e7
_LOG_WEIGHT_BOUND = 18.0
# warm starts are clipped just inside the bounds, so no fit starts on one
_LOG_WEIGHT_START_LIMIT = _LOG_WEIGHT_BOUND - 1.0
# log(alpha) bounds for the negative binomial dispersion: alpha from about 0.007 to 55
_LOG_DISPERSION_BOUNDS = (-5.0, 4.0)
# starting log(alpha), i.e. alpha = 1
_LOG_DISPERSION_START = 0.0
# iteration cap for each L-BFGS-B fit
_MAX_FIT_ITERATIONS = 300
# added to the expected bulk so log(mu) stays finite in regions with no signal
_MU_FLOOR = 1e-9
# rounds of down-weighting poorly fitting regions and refitting
_N_REWEIGHT_ROUNDS = 4
# Huber tuning constant: regions within this many SDs of the fit keep full weight
_HUBER_K = 1.5
# added to the residual variance so single reads in sparse bulks are not outliers
_RESIDUAL_VARIANCE_PSEUDOCOUNT = 1.0
# floor on residuals before dividing by them
_RESIDUAL_FLOOR = 1e-9
# a total loss below this fraction of the full log-likelihood is optimizer noise
_EVIDENCE_REL_TOL = 1e-7
# divide-by-zero guard for the evidence, relative to the total loss
_EVIDENCE_REL_EPS = 1e-6
# a cluster log-weight below this is stuck: its gradient on the log scale is
# w times the gradient on the original scale, about 3e-7 of it here, so the
# optimizer cannot move it back up even if the bulk supports the cluster
_STUCK_LOG_WEIGHT = -15.0
# stuck clusters are restarted together at this share of the cluster signal
_RESCUE_FRACTION = 0.02
# preflight_min_fraction used when the caller leaves it unset, per preflight method
PREFLIGHT_MIN_FRACTION_DEFAULTS = {"count": 0.03, "nusvr": 0.035}
logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(message)s", level=logging.INFO
)


def load_bulk_signal(region: pd.DataFrame, bulk_bws: tuple) -> pd.Series:
    """
    Load the bulk signal in each region from the bulk bigWig files

    Parameters
    ----------
    region : pd.DataFrame
        Regions, with chromosome, start and end in columns 0, 1 and 2
    bulk_bws : tuple
        Paths to the bulk bigWig files, such as the plus- and minus-strand
        tracks. None or empty entries are skipped.

    Returns
    -------
    signals : pd.Series
        Strand-aggregated bulk signal: the sum of absolute values over all
        bigWig files in each region. Regions on a chromosome that none of the
        bigWigs have are NaN, so the caller can leave them out. Other regions
        that cannot be read (interval out of bounds, or chromosome missing from
        one of the bigWigs) are set to 0. Both counts are logged as warnings.

    Raises
    ------
    FileNotFoundError
        If a given bigWig path does not exist.
    ValueError
        If no bigWig path is given, if no region's chromosome is in the
        bigWigs (usually different chromosome names), or if more than half of
        the remaining regions cannot be read (usually a different genome
        build).
    """
    bw_paths = [bbw for bbw in bulk_bws if bbw]
    missing = [bbw for bbw in bw_paths if not os.path.exists(bbw)]
    if missing:
        raise FileNotFoundError(f"Bulk bigWig file(s) not found: {missing}")
    if not bw_paths:
        raise ValueError("No bulk bigWig file was given for the preflight check")
    bw_objs = [pyBigWig.open(bbw) for bbw in bw_paths]
    bulk_chroms = set().union(*(bwo.chroms().keys() for bwo in bw_objs))
    in_bulk = region[0].astype(str).isin(bulk_chroms)
    if not in_bulk.any():
        for bwo in bw_objs:
            bwo.close()
        raise ValueError(
            "None of the regions' chromosomes are in the bulk bigWigs (regions use "
            f"e.g. {sorted(region[0].astype(str).unique())[:3]}, the bigWigs "
            f"{sorted(bulk_chroms)[:3]}). Check that they use the same chromosome "
            "names."
        )
    n_failed = 0

    def row_atom_func(row):
        nonlocal n_failed
        if str(row[0]) not in bulk_chroms:
            return np.nan
        try:
            return np.abs(
                [
                    v if v is not None else 0.0
                    for v in [
                        bw.stats(row[0], row[1], row[2], type="sum", exact=True)[0]
                        for bw in bw_objs
                    ]
                ]
            ).sum()
        except RuntimeError:
            # pyBigWig raises RuntimeError for a chromosome missing from one of
            # the bigWigs or an interval outside its bounds
            n_failed += 1
            return 0.0

    try:
        values = region.apply(row_atom_func, axis=1)
    finally:
        for bwo in bw_objs:
            bwo.close()
    n_absent = int((~in_bulk).sum())
    if n_absent > 0:
        logger.warning(
            f"{n_absent} / {len(region)} regions are on chromosomes missing from the "
            "bulk bigWigs and are left out of the preflight check"
        )
    n_present = len(region) - n_absent
    if n_failed > 0:
        message = (
            f"Could not read bulk signal for {n_failed} / {n_present} regions on "
            "chromosomes in the bulk bigWigs (interval out of bounds, or chromosome "
            "missing from one of the bigWigs)"
        )
        if n_failed > n_present / 2:
            raise ValueError(
                f"{message}. Check that the peaks and the bulk bigWigs use the "
                "same genome build."
            )
        logger.warning(f"{message}; their bulk signal is set to 0")
    return values


def build_aggregated_counts_table(
    fragment_files_dict: dict,
    regions: pybedtools.BedTool,
    barcodes: pd.DataFrame,
    n_aggs: int = 5,
    min_cells_required: int = 20,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, tuple]:
    """
    Build aggregated counts table

    Parameters
    ----------
    fragment_files_dict : dict
        key: name of the corresponding cluster
        value: path to the fragment file
    regions : pybedtools.BedTool
        peak regions
    barcodes : pd.DataFrame
        barcode (column 0) and its corresponding cluster (column 1)
    n_aggs : int
        Number of aggregations
    min_cells_required : int

    seed : Optional[int]
        Seed for sampling cells into each aggregation

    Returns
    -------
    counts_mat : np.ndarray
        Aggregated counts table
    ordered_groups : tuple
        Column names for the counts_mat
    """
    logger.info("Grouping barcodes")
    barcode_groups = barcodes.groupby(1)
    ordered_groups = list(sorted(fragment_files_dict.keys()))
    n_cell_types = len(ordered_groups)
    n_regions = len(regions)
    counts_mat = np.zeros((n_cell_types, n_aggs, n_regions))
    group_sizes = barcode_groups.size()
    rng = np.random.default_rng(seed)

    to_be_removed = set()
    for i in range(n_aggs):
        logger.info(f"Generating aggregated profiles: {i + 1} / {n_aggs}")
        for ct, size in group_sizes.items():
            if ct not in fragment_files_dict:
                continue
            idx = ordered_groups.index(ct)
            if size < min_cells_required or size // 2 < 1:
                to_be_removed.add((idx, ct))
                continue
            fragments = pd.read_csv(fragment_files_dict[ct], sep="\t", header=None)
            # sample cells
            sample_size = size // 2
            sampled_cells = set(
                rng.choice(
                    barcode_groups.get_group(ct)[0].to_numpy(),
                    sample_size,
                    replace=False,
                )
            )
            sampled_frags = fragments.loc[fragments[3].isin(sampled_cells)]
            n_sampled_frags = sampled_frags.shape[0]
            logger.info(
                f"Sampled {sample_size} cells and {n_sampled_frags} fragments for {ct}"
            )
            if n_sampled_frags == 0:
                logger.warning(
                    f"The cells sampled for {ct} carry no fragments; "
                    "excluding this cluster from the preflight check"
                )
                to_be_removed.add((idx, ct))
                continue

            tmp_frags = fragment_files_dict[ct] + ".tmp"
            sampled_frags.to_csv(tmp_frags, sep="\t", header=False, index=False)
            # get aggregated counts
            logger.info(f"Building counts table for {ct}")
            try:
                cov = regions.coverage(pybedtools.BedTool(tmp_frags)).to_dataframe(
                    disable_auto_names=True, header=None
                )[3]
                # normalize by depth
                counts_mat[idx, i, :] = cov * (1_000000.0 / n_sampled_frags)
            finally:
                if os.path.exists(tmp_frags):
                    os.remove(tmp_frags)
    if len(to_be_removed) > 0:
        all_cts = list(range(n_cell_types))
        for ci, ct in to_be_removed:
            if ci in all_cts:
                all_cts.remove(ci)
            if ct in ordered_groups:
                ordered_groups.remove(ct)

        counts_mat = counts_mat[all_cts, :, :]
    return counts_mat, tuple(ordered_groups)


def plot_signature_mat(sig_df: pd.DataFrame, save_to: str):
    """
    Plot signature matrix

    Parameters
    ----------
    sig_df : pd.DataFrame
        Signature matrix
    save_to : str
        Save plot to this folder

    Returns
    -------

    """
    fig, ax = plt.subplots()
    im = ax.imshow(sig_df, aspect="auto", interpolation="none")
    ax.set_xticks(np.arange(sig_df.shape[1]))
    ax.set_xticklabels(sig_df.columns, rotation=45, ha="right")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(save_to, "signatures.png"))
    plt.close()


def get_signature_distribution(
    counts_mat: np.ndarray,
    regions_df: pd.DataFrame,
    counts_mat_labels: tuple,
    save_to: str,
    qval_cutoff: float = 0.01,
    fc_cutoff: float = 2.0,
    max_top_n: int = 1000,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Find signature regions for each cluster and collect their signal

    For each cluster, regions more accessible than in the other clusters
    (one-sided Welch t-test, BH q-value below qval_cutoff, fold change above
    fc_cutoff) are candidates, ranked by fold change. Every cluster then gets the
    same number of signature regions, top_n = min(max_top_n, the smallest
    non-zero candidate count), and the union of these regions is returned. A
    warning is logged when the candidates push top_n below
    _MIN_SIGNATURES_PER_CLUSTER, because the count model's evidence is then low
    for every cluster.

    Parameters
    ----------
    counts_mat : np.ndarray
        Aggregated counts matrix. Shape: n_ct, n_agg, n_regions
    regions_df : pd.DataFrame
        Regions dataframe, with the bulk signal in a column named "bulk".
        Columns with each cluster's p-value, q-value and fold change are added
        to it in place.
    counts_mat_labels : tuple
        Column names for the counts_mat. A cluster may be named "bulk": the bulk
        signal is kept apart from the cluster columns.
    save_to : str
        Save outputs to this folder (signatures.csv and signatures.png)
    qval_cutoff : float
        Q-value cutoff for a region to be considered a signature
    fc_cutoff : float
        Fold-change cutoff for a region to be considered a signature
    max_top_n : int
        Maximum number of signature candidates to consider for each cluster

    Returns
    -------
    raw_array : tuple[np.ndarray, np.ndarray]
        Signature matrix (mean over the aggregations), shape:
        n_signature_regions, n_ct, and the bulk vector, shape:
        n_signature_regions. n_signature_regions is at most top_n * n_ct, fewer
        when clusters share regions.
    qnorm_array : tuple[np.ndarray, np.ndarray]
        The same, with each cluster's column quantile-normalized to the bulk
        distribution over all regions. The bulk vector is unchanged, since it is
        the reference.

    Raises
    ------
    ValueError
        If no cluster has any candidate region.
    """
    n_cell_types = len(counts_mat_labels)

    all_candidates = {}
    for c_i, c in enumerate(counts_mat_labels):
        logger.info(f"Identifying open chromatin signatures for {c}")
        other_cols = list(range(n_cell_types))
        other_cols.remove(c_i)
        g1 = counts_mat[[c_i], :, :].reshape(-1, counts_mat.shape[-1])
        g2 = counts_mat[other_cols, :, :].reshape(-1, counts_mat.shape[-1])
        # p/q-value
        pvals = np.nan_to_num(
            ttest_ind(g1, g2, axis=0, equal_var=False, alternative="greater").pvalue,
            nan=1.0,
        )
        regions_df[f"{c}_pval"] = pvals
        qvals = false_discovery_control(pvals, method="bh")
        regions_df[f"{c}_qval"] = qvals
        # fold change
        regions_df[f"{c}_fc"] = g1.mean(axis=0) / (g2.mean(axis=0) + 1e-8)

        c_candidates = regions_df.loc[
            (regions_df[f"{c}_qval"] < qval_cutoff)
            & (regions_df[f"{c}_fc"] > fc_cutoff),
            (f"{c}_fc", "bulk"),
        ].sort_values(by=f"{c}_fc", ascending=False)
        if c_candidates.shape[0] == 0:  # cannot find signatures
            logger.warning(f"Cannot identify any signatures for cluster {c}")
        all_candidates[c] = c_candidates

    non_empty = [len(c) for c in all_candidates.values() if len(c) > 0]
    if not non_empty:
        raise ValueError(
            "Preflight check could not identify signature regions for any cell "
            f"type/cluster at qval < {qval_cutoff} and fold change > {fc_cutoff}. "
            "Relax --candidate-qval / --candidate-fc, increase --n-aggs, or skip "
            "the check with --skip-preflight."
        )
    top_n = min(max_top_n, min(non_empty))
    logger.info(
        f"For each cell type/cluster, the top {top_n} differentially accessible regions will serve as signatures"
    )
    if top_n < min(max_top_n, _MIN_SIGNATURES_PER_CLUSTER):
        limiting = sorted(
            c for c, cands in all_candidates.items() if len(cands) == top_n
        )
        logger.warning(
            f"Only {top_n} signature regions per cell type/cluster, limited by "
            f"{limiting}. With so few regions the count model's evidence is low "
            "for every cluster, so small clusters that are present in the bulk "
            "may be excluded. Consider relaxing --candidate-qval / --candidate-fc "
            "or increasing --n-aggs."
        )
    candidate_indexes = []

    for c, candidates in all_candidates.items():
        sub = candidates[:top_n]
        candidate_indexes.extend(sub.index.to_list())

    counts_mean = counts_mat.mean(axis=1)
    signature_idx = list(dict.fromkeys(candidate_indexes))
    final_sig_mat = np.log1p(counts_mean[:, signature_idx]).T
    region_names = (
        regions_df[0]
        .astype(str)
        .str.cat(regions_df[1].astype(str), sep=":")
        .str.cat(regions_df[2].astype(str), sep="-")
    )
    final_sig = pd.DataFrame(
        final_sig_mat,
        index=region_names[signature_idx],
        columns=list(counts_mat_labels),
    )
    final_sig.to_csv(os.path.join(save_to, "signatures.csv"))

    # keep the bulk apart: a cluster named "bulk" would overwrite that column below
    bulk_values = regions_df["bulk"].to_numpy(dtype=float, copy=True)
    sig_regions = regions_df.copy()
    qn_sig_regions = regions_df.copy()
    for c_i, c in enumerate(counts_mat_labels):
        sig_regions[c] = counts_mean[c_i, :]
        qn_sig_regions[c] = counts_mean[c_i, :]
    sig_regions = sig_regions.loc[signature_idx].copy().reset_index(drop=True)

    ref_ranks = pd.Series(bulk_values).rank(method="min").to_numpy()
    sorted_indices = np.argsort(ref_ranks)
    sorted_ref_ranks = ref_ranks[sorted_indices]
    sorted_ref_values = bulk_values[sorted_indices]
    for c in counts_mat_labels:
        col_ranks = qn_sig_regions[c].rank(method="min")
        qn_sig_regions[c] = np.interp(
            col_ranks, sorted_ref_ranks, sorted_ref_values, left=0
        )
    qn_sig_regions = qn_sig_regions.loc[signature_idx].copy().reset_index(drop=True)

    plot_signature_mat(final_sig, save_to)
    col_lst = list(counts_mat_labels)
    # the bulk is the quantile-normalization reference, so it is the same in both
    sig_bulk = bulk_values[regions_df.index.get_indexer(signature_idx)]
    return (
        (
            np.asarray(sig_regions[col_lst].values),
            sig_bulk,
        ),
        (
            np.asarray(qn_sig_regions[col_lst].values),
            sig_bulk.copy(),
        ),
    )


def frac_based_diagnose(
    A: np.ndarray,
    b: np.ndarray,
    cluster_labels: tuple,
    nu: float = 0.85,
    detection_cutoff: float = 0.04,
) -> set:
    """
    Find clusters that are absent from the bulk with nu-SVR

    A linear nu-SVR is fitted with the bulk as the response and the signature
    columns as predictors. Negative coefficients are set to 0, the rest are
    normalized to fractions, and clusters below detection_cutoff are excluded.
    If every coefficient is zero or negative, fractions cannot be estimated: a
    warning is logged and no cluster is excluded.

    Parameters
    ----------
    A : np.ndarray
        Signature signal values, shape: n_regions, n_clusters
    b : np.ndarray
        Bulk signal values
    cluster_labels : tuple
        Cluster names, in the column order of A
    nu : Optional[float]
        nu for NuSVR, see sklearn's documentation. Range: [0., 1.]
    detection_cutoff : Optional[float]
        Clusters with estimated fractions below this are excluded

    Returns
    -------
    to_exclude : set
        Clusters that may not exist in the bulk
    """
    to_exclude = set()

    # nu-SVR
    regr = NuSVR(C=1.0, nu=nu, kernel="linear")
    res = regr.fit(A, b)
    nv_coefs = np.clip(res.coef_.flatten(), a_min=0.0, a_max=None)
    if np.sum(nv_coefs) <= 0:
        logger.warning(
            "v-SVR: every coefficient is zero or negative, so fractions cannot be "
            "estimated; keeping all clusters. Consider --preflight-method count "
            "or --skip-preflight."
        )
        return to_exclude
    normed_coef = nv_coefs / np.sum(nv_coefs)
    logger.info(f"Estimation from v-SVR: {normed_coef} ({res.score(A, b)})")

    final_est = (nv_coefs / np.sum(nv_coefs)).flatten()
    for c, f in zip(cluster_labels, final_est):
        if f < detection_cutoff:
            logger.warning(
                f"v-SVR: Cell type / cluster {c} may not exist in the bulk library as the estimated fraction is {f}"
            )
            logger.warning(
                f"Cell type / cluster {c} will be excluded from downstream analysis."
            )
            to_exclude.add(c)
    return to_exclude


def _nb_loglik(
    X: np.ndarray, b: np.ndarray, weights: np.ndarray, log_alpha: float
) -> np.ndarray:
    """
    Per-region negative binomial log-likelihood with mean X @ weights

    Parameters
    ----------
    X : np.ndarray
        Design matrix, shape: n_regions, n_columns (cluster profiles, plus a
        column of ones for the background)
    b : np.ndarray
        Bulk signal per region. Need not be integers: gammaln extends the
        factorials to real values.
    weights : np.ndarray
        Non-negative weight per column of X, on the original scale
    log_alpha : float
        log of the dispersion alpha, with Var(b) = mu + alpha * mu^2

    Returns
    -------
    loglik : np.ndarray
        Log-likelihood of each region, shape: n_regions
    """
    # NB in the mean-dispersion form: size r = 1 / alpha. Large r (small alpha)
    # approaches a Poisson; small r allows much more spread than a Poisson.
    r = np.exp(-log_alpha)
    # expected bulk per region; the floor keeps log(mu) finite where X @ weights is 0
    mu = X @ weights + _MU_FLOOR
    # log P(b) = log Gamma(b + r) - log Gamma(r) - log b!
    #            + r * log(r / (r + mu)) + b * log(mu / (r + mu))
    # i.e. the NB pmf with success probability p = r / (r + mu)
    return (
        gammaln(b + r)
        - gammaln(r)
        - gammaln(b + 1)
        + r * np.log(r / (r + mu))
        + b * np.log(mu / (r + mu))
    )


def _clip_start(theta: np.ndarray) -> np.ndarray:
    """Clip the log-weights of a warm start just inside their bounds; keep log(alpha)"""
    return np.append(
        np.clip(theta[:-1], -_LOG_WEIGHT_START_LIMIT, _LOG_WEIGHT_START_LIMIT),
        theta[-1],
    )


def _fit_nb(
    X: np.ndarray, b: np.ndarray, start: np.ndarray, region_weights: np.ndarray
) -> np.ndarray:
    """
    Fit b ~ NB(X @ exp(theta[:-1]), dispersion=exp(theta[-1])) by weighted maximum likelihood

    Weights are parameterized on the log scale so they stay non-negative.

    Parameters
    ----------
    X : np.ndarray
        Design matrix, shape: n_regions, n_columns
    b : np.ndarray
        Bulk signal per region
    start : np.ndarray
        Starting theta: n_columns log-weights, then log(alpha)
    region_weights : np.ndarray
        How much each region counts in the fit (the v_j of the down-weighting
        step); they scale each region's log-likelihood, not its expected bulk

    Returns
    -------
    theta : np.ndarray
        Fitted log-weights, then the fitted log(alpha)
    """

    # theta = [log w_1, ..., log w_m, log alpha]. Fitting logs keeps every weight
    # positive without constraints and lets weights span many orders of magnitude.
    def objective(theta):
        w = np.exp(theta[:-1])
        r = np.exp(-theta[-1])  # size r = 1 / alpha
        mu = X @ w + _MU_FLOOR
        # d loglik / d mu, per region:
        #   d/dmu [r log(r / (r + mu)) + b log(mu / (r + mu))] = b / mu - (b + r) / (r + mu)
        d_mu = b / mu - (b + r) / (r + mu)
        # d loglik / d r, per region (digamma is the derivative of gammaln):
        #   psi(b + r) - psi(r) + log(r / (r + mu)) + 1 - (r + b) / (r + mu)
        d_r = (
            digamma(b + r) - digamma(r) + np.log(r / (r + mu)) + 1 - (r + b) / (r + mu)
        )
        # chain rule to the log scale, and a minus sign because we minimize
        # the negative weighted log-likelihood:
        #   log w_k:   d mu_j / d log w_k = X_jk * w_k
        #              -> -sum_j v_j * d_mu_j * X_jk * w_k
        #   log alpha: d r / d log alpha = -r
        #              -> -sum_j v_j * d_r_j * (-r) = +r * sum_j v_j * d_r_j
        grad = np.append(
            -(X.T @ (region_weights * d_mu)) * w, (region_weights * d_r).sum() * r
        )
        return -(region_weights * _nb_loglik(X, b, w, theta[-1])).sum(), grad

    # log-weights within +/- _LOG_WEIGHT_BOUND (a weight can get as low as about
    # 1.5e-8, which is how an absent cluster ends up); log(alpha) within
    # _LOG_DISPERSION_BOUNDS, which keeps r away from 0 and infinity
    bounds = [(-_LOG_WEIGHT_BOUND, _LOG_WEIGHT_BOUND)] * X.shape[1] + [
        _LOG_DISPERSION_BOUNDS
    ]
    return minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": _MAX_FIT_ITERATIONS},
    ).x


def _rescue_stuck(
    X: np.ndarray,
    b: np.ndarray,
    theta: np.ndarray,
    region_weights: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """
    Refit with stuck cluster weights lifted off the lower bound; keep it if it fits better

    Weights are fitted as log w, so once a weight reaches the lower bound its
    gradient is close to 0 and L-BFGS-B cannot bring it back, even when the
    bulk supports the cluster. The stuck clusters are lifted together to
    _RESCUE_FRACTION of the cluster signal and the fit is rerun. The restart is
    kept only if it raises the weighted log-likelihood, so a cluster that is
    really absent goes back down or the original fit is returned.

    Parameters
    ----------
    X : np.ndarray
        Design matrix, shape: n_regions, n_columns (clusters, then background)
    b : np.ndarray
        Bulk signal per region
    theta : np.ndarray
        Fitted log-weights, then log(alpha), as returned by _fit_nb
    region_weights : np.ndarray
        Region weights the fit was made with
    n_clusters : int
        Number of cluster columns at the start of X

    Returns
    -------
    theta : np.ndarray
        The better of the restarted and the given fit
    """
    stuck = theta[:n_clusters] < _STUCK_LOG_WEIGHT
    free_total = np.exp(theta[:n_clusters][~stuck]).sum()
    if not stuck.any() or free_total <= 0:
        return theta
    start = theta.copy()
    start[:n_clusters][stuck] = np.log(
        _RESCUE_FRACTION / (1.0 - _RESCUE_FRACTION) * free_total
    )
    restarted = _fit_nb(X, b, _clip_start(start), region_weights)

    def weighted_ll(t):
        return (region_weights * _nb_loglik(X, b, np.exp(t[:-1]), t[-1])).sum()

    if weighted_ll(restarted) > weighted_ll(theta):
        return restarted
    return theta


def count_based_diagnose(
    A: np.ndarray,
    b: np.ndarray,
    cluster_labels: tuple,
    min_evidence: float = 3.5,
    min_fraction: float = 0.03,
) -> set:
    """
    Find clusters that are absent from the bulk with a count model

    The bulk is modelled as a non-negative sum of the reference profiles plus a
    uniform background, with negative binomial noise: cell types add up on the
    original scale, while the noise grows with the signal. Regions that fit poorly
    are down-weighted, so a few outliers cannot hold up an absent cluster. After
    each fit, cluster weights stuck at the lower bound are restarted once, and the
    restart is kept if it fits better (_rescue_stuck). Each
    cluster is then left out in turn, and the per-region loss in log-likelihood
    is summarized as a z-like score: its mean over its standard error, which is
    the one-sample t-statistic times sqrt(n / (n - 1)). A total loss within
    optimizer noise of the full fit's log-likelihood (_EVIDENCE_REL_TOL) scores 0. A
    cluster is excluded only if its estimated fraction is small and the bulk does
    not support it. If the bulk has no signal in the signature regions, no
    cluster is excluded.

    Parameters
    ----------
    A : np.ndarray
        Signature signal values, shape: n_regions, n_clusters
    b : np.ndarray
        Bulk signal values
    cluster_labels : tuple
        Cluster names, in the column order of A
    min_evidence : float
        Clusters scoring at least this much are always kept
    min_fraction : float
        Clusters with an estimated fraction of at least this much are always kept

    Returns
    -------
    to_exclude : set
        Clusters that may not exist in the bulk
    """
    to_exclude = set()
    b = np.asarray(b, dtype=float)
    if b.sum() <= 0:
        logger.warning("No bulk signal in the signature regions, keeping all clusters")
        return to_exclude

    n_regions, n_clusters = A.shape
    X = np.column_stack([A, np.ones(n_regions)])
    start = np.append(
        np.full(n_clusters + 1, np.log(b.mean() / X.sum(axis=1).mean())),
        _LOG_DISPERSION_START,
    )
    region_weights = np.ones(n_regions)
    full = _fit_nb(X, b, _clip_start(start), region_weights)
    full = _rescue_stuck(X, b, full, region_weights, n_clusters)
    for _ in range(_N_REWEIGHT_ROUNDS):
        mu = X @ np.exp(full[:-1]) + _MU_FLOOR
        residuals = np.abs(b - mu) / np.sqrt(
            mu + mu**2 * np.exp(full[-1]) + _RESIDUAL_VARIANCE_PSEUDOCOUNT
        )
        region_weights = np.minimum(
            1.0, _HUBER_K / np.maximum(residuals, _RESIDUAL_FLOOR)
        )
        full = _fit_nb(X, b, _clip_start(full), region_weights)
        full = _rescue_stuck(X, b, full, region_weights, n_clusters)
    full_ll = _nb_loglik(X, b, np.exp(full[:-1]), full[-1])
    weights = np.exp(full[:n_clusters])
    fractions = weights / weights.sum()

    for i, c in enumerate(cluster_labels):
        others = [k for k in range(n_clusters + 1) if k != i]
        reduced = _fit_nb(
            X[:, others],
            b,
            _clip_start(np.append(full[others], full[-1])),
            region_weights,
        )
        loss = region_weights * (
            full_ll - _nb_loglik(X[:, others], b, np.exp(reduced[:-1]), reduced[-1])
        )
        total = loss.sum()
        # losses within optimizer noise of the full fit's log-likelihood carry no evidence;
        # past that, the epsilon scales with the loss so the score stays scale-free
        if abs(total) <= _EVIDENCE_REL_TOL * max(
            abs((region_weights * full_ll).sum()), 1.0
        ):
            evidence = 0.0
        else:
            evidence = total / (
                loss.std() * np.sqrt(n_regions) + _EVIDENCE_REL_EPS * abs(total)
            )
        logger.info(
            f"Count model: {c} fraction={fractions[i]:.4f} evidence={evidence:.2f}"
        )
        if fractions[i] < min_fraction and evidence < min_evidence:
            logger.warning(
                f"Count model: Cell type / cluster {c} may not exist in the bulk library "
                f"(estimated fraction {fractions[i]:.4f}, evidence {evidence:.2f})"
            )
            to_exclude.add(c)
    return to_exclude


def preflight_check(
    fragment_files: dict,
    barcodes: pd.DataFrame,
    regions: pd.DataFrame,
    bulks: tuple[str, str],
    n_aggs: int = 5,
    max_top_n: int = 1000,
    qval_cutoff: float = 0.01,
    fc_cutoff: float = 2.0,
    nu: float = 0.85,
    min_cells_required: int = 20,
    use_qnorm: bool = False,
    save_to: str = ".",
    preflight_method: str = "count",
    preflight_min_evidence: float = 3.5,
    preflight_min_fraction: Optional[float] = None,
    seed: Optional[int] = None,
) -> Iterable:
    """
    Run preflight check to find clusters that may not exist in the bulk library

    Parameters
    ----------
    fragment_files : dict
        key: name of the cluster
        value: path to its fragment file
    barcodes : pd.DataFrame
        barcode (column 0) and its corresponding cluster (column 1)
    regions : pd.DataFrame
        Accessible regions, with chromosome, start and end in columns 0, 1 and 2
    bulks : tuple[str, str]
        Paths to the plus- and minus-strand bulk bigWig files. An empty or None
        entry is skipped.
    n_aggs : int
        {n_aggs}
    max_top_n : int
        {max_top_n}
    qval_cutoff : float
        {qval_cutoff}
    fc_cutoff : float
        {fc_cutoff}
    nu : float
        {preflight_nu}
    min_cells_required : int
        {min_cells_required}
    use_qnorm : bool
        {use_qnorm}
    save_to : str
        Save outputs to this folder (signatures.csv and signatures.png)
    preflight_method : str
        {preflight_method}
    preflight_min_evidence : float
        {preflight_min_evidence}
    preflight_min_fraction : Optional[float]
        {preflight_min_fraction} None picks the default for preflight_method.
    seed : Optional[int]
        {seed}

    Returns
    -------
    to_be_excluded : Iterable
        Cell types to be excluded from downstream analysis: those with too few
        cells or fragments in the reference, plus those the chosen method finds
        missing from the bulk

    Raises
    ------
    FileNotFoundError
        If a bulk bigWig file does not exist.
    ValueError
        If the bulk cannot be read in most regions, fewer than 2 clusters pass
        the reference filters, no cluster has signature regions, or
        preflight_method is unknown.
    """.format(**PARAM_DESC)
    if preflight_method not in PREFLIGHT_MIN_FRACTION_DEFAULTS:
        raise ValueError(f"Unknown preflight method: {preflight_method}")
    if preflight_min_fraction is None:
        preflight_min_fraction = PREFLIGHT_MIN_FRACTION_DEFAULTS[preflight_method]
    if regions.shape[1] > 3:
        regions = regions[[0, 1, 2]]
    regions = regions.drop_duplicates().copy().reset_index(drop=True)
    logger.info("Loading signal from the bulk library")
    regions_bulk = load_bulk_signal(regions, bulks)
    # leave out regions on chromosomes the bulk bigWigs don't have (NaN)
    in_bulk = regions_bulk.notna().to_numpy()
    regions = regions.loc[in_bulk].reset_index(drop=True)
    regions_bulk = regions_bulk.loc[in_bulk].reset_index(drop=True)
    regions_bed = pybedtools.BedTool.from_dataframe(regions)
    ext_regions = regions.copy()
    ext_regions["bulk"] = regions_bulk

    counts_mat, cluster_labels = build_aggregated_counts_table(
        fragment_files, regions_bed, barcodes, n_aggs, min_cells_required, seed=seed
    )
    logger.info(f"Counts table ready, shape: {counts_mat.shape}")
    to_be_excluded = set(fragment_files.keys()).difference(set(cluster_labels))
    if len(to_be_excluded) > 0:
        logger.info(
            f"Clusters {to_be_excluded} will be excluded because of low fragment counts in the reference"
        )
    if len(cluster_labels) < 2:
        raise ValueError(
            f"Only {len(cluster_labels)} cluster(s) survived the reference quality "
            f"filters (excluded: {sorted(to_be_excluded)}); at least 2 are needed to "
            "identify signatures. Lower --min-cells-required or skip the check with "
            "--skip-preflight."
        )

    # find signatures
    (A, b), (Aq, bq) = get_signature_distribution(
        counts_mat,
        ext_regions,
        cluster_labels,
        save_to,
        qval_cutoff,
        fc_cutoff,
        max_top_n,
    )

    # Preflight check
    if use_qnorm:
        A, b = Aq, bq
    if preflight_method == "count":
        excluded = count_based_diagnose(
            A,
            b,
            cluster_labels,
            min_evidence=preflight_min_evidence,
            min_fraction=preflight_min_fraction,
        )
    elif preflight_method == "nusvr":
        excluded = frac_based_diagnose(
            A, b, cluster_labels, nu, detection_cutoff=preflight_min_fraction
        )
    else:
        raise ValueError(f"Unknown preflight method: {preflight_method}")
    return to_be_excluded.union(excluded)

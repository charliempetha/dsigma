"""Module containing jackknife resampling functions."""

import warnings
import numpy as np
import healpy as hp
import astropy.units as u
from sklearn.cluster import DBSCAN, MiniBatchKMeans
from scipy.spatial import cKDTree
from astropy.table import Table
from scipy.ndimage import gaussian_filter
from scipy.spatial import SphericalVoronoi

from .stacking import get_boost
from .helpers import spherical_to_cartesian

# import multiprocessing as mp
# mp.set_start_method('spawn', force=True)

from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits  # installed with scikit-learn
from tqdm.auto import tqdm


__all__ = [
    "compute_jackknife_fields",
    "compress_jackknife_fields",
    "smooth_correlation_matrix",
    "jackknife_resampling",
    "jackknife_field_sizes",
]


def compute_jackknife_fields(
    table, centers, distance_threshold=1, weights=None, seed=None
):
    """Compute the centers for jackknife regions using DBSCAN and KMeans.

    The function first runs DBSCAN to identify continous fields of points.
    Afterwards, KMeans clustering is run. The initial cluster centers are
    random points from each continous field. The number of initial cluster
    centers per field is determined according to the total weight of each
    continous field. The centers are defined in cartesian coordinates on a unit
    sphere.

    Parameters
    ----------
    table : astropy.table.Table
        Catalog containing objects. The catalog needs to have coordinates and
        field IDs. The jackknife field for each galaxy will be added in the
        `field_jk` column.
    centers : int or numpy.ndarray
        If int, total number of jackknife fields. Otherwise, the centers
        returned from a previous call to that function. This allows for
        different samples to have the same jackknife fields.
    distance_threshold : float, optional
        The angular separation in degrees used to link points and calculate
        continous fields before running KMeans. Default is 1.
    weights : None or numpy.ndarray
        Per-lens weights for clustering. If None, assume the same weight for
        all points. Default is None.
    seed : int or None, optional
        Random seed to initialize the random number generator. Default is
        ``None``.

    Returns
    -------
    centers : numpy.ndarray
        The coordinates of the centers of the jackknife regions.

    """
    x, y, z = spherical_to_cartesian(table["ra"].data, table["dec"].data)
    xyz = np.column_stack((x, y, z))
    xyz = np.column_stack(spherical_to_cartesian(table["ra"].data, table["dec"].data))

    if isinstance(centers, np.ndarray):
        kdtree = cKDTree(centers)
        table["field_jk"] = kdtree.query(xyz)[1]
        return centers

    if weights is None:
        weights = np.ones(len(table))

    n_jk = centers

    if not isinstance(distance_threshold, u.quantity.Quantity):
        distance_threshold *= u.deg

    eps = np.sqrt(2 - 2 * np.cos(distance_threshold.to(u.rad).value))
    c = DBSCAN(eps=eps, algorithm="kd_tree").fit(xyz).labels_

    w_c = np.bincount(c[c != -1], weights=weights[c != -1])
    if n_jk < len(w_c):
        raise RuntimeError(
            "The number of jackknife regions cannot be smaller than the "
            + "number of continous fields. Try increasing `distance_threshold`"
            + " or decreasing `centers`."
        )

    # Assign the number of jackknife fields according to the total number of
    # objects in each field.
    n_jk_per_c = np.diff(
        np.rint(np.cumsum(w_c) / np.sum(w_c) * n_jk).astype(int), prepend=0
    )

    # It can happen that one field is assigned 0 jackknife fields. In this
    # case, we will assign 1.
    while np.any(w_c[n_jk_per_c == 0] > 0):
        n_jk_per_c[np.argmin(n_jk_per_c)] += 1
        n_jk_per_c[np.argmax(n_jk_per_c)] -= 1

    rng = np.random.default_rng(seed)

    init = np.zeros((0, 3))
    for i in range(len(w_c)):
        mask = i != c
        if w_c[i] > 0:
            init = np.vstack(
                [
                    init,
                    xyz[~mask][
                        np.random.choice(
                            np.sum(~mask),
                            n_jk_per_c[i],
                            replace=False,
                            p=weights[~mask] / w_c[i],
                        )
                    ],
                ]
            )

    kmeans = MiniBatchKMeans(
        n_clusters=n_jk, init=init, n_init=1, random_state=int(rng.integers(2**31))
    )
    centers = kmeans.fit(
        xyz[weights > 0], sample_weight=weights[weights > 0]
    ).cluster_centers_
    compute_jackknife_fields(table, centers)

    return centers


def compress_jackknife_fields(table):
    """Sum together all lenses in each jackknife field.

    After assigning jackknife fields, for most applications, we do not need
    information on individual objects anymore. Compress the information in each
    jackknife field by taking weighted averages. The only exception is the
    weight column where the sum is taken.

    Parameters
    ----------
    table : astropy.table.Table
        Catalog containing objects. The catalog needs to have been assigned
        jackknife fields.

    Returns
    -------
    table_jk : astropy.table.Table
        Catalog containing the information for each jackknife field. It has
        exactly as many rows as there are jackknife fields.

    """
    all_field_jk = np.unique(table["field_jk"])
    table_jk = Table(table[: len(all_field_jk)], copy=True)

    for i, field_jk in enumerate(all_field_jk):
        mask = table["field_jk"] == field_jk
        for key in table.colnames:
            if key == "field_jk":
                table_jk[i][key] = table[key][mask][0]
            elif key in ["w_sys", "sum 1"]:
                table_jk[i][key] = np.sum(table[key][mask], axis=0)
            else:
                with warnings.catch_warnings():
                    if np.any(np.isnan(table[key][mask])):
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                    table_jk[i][key] = np.average(
                        table[key][mask], weights=table["w_sys"][mask], axis=0
                    )

    return table_jk


def smooth_correlation_matrix(cor, sigma, exclude_diagonal=True):
    """Apply a simple gaussian filter on a correlation matrix.

    Parameters
    ----------
    cor : numpy.ndarray
        Correlation matrix.
    sigma : int
        Scale of the gaussian filter.
    exclude_diagonal : bool, optional
        Whether to exclude the diagonal from the smoothing. That is what should
        be done generally because the diagonal is 1 by definition. Default is
        True.

    Returns
    -------
    cor_new : numpy.ndarray
        Smoothed correlation matrix.

    """
    n_dim = len(np.diag(cor))
    cor_new = np.copy(cor)

    if exclude_diagonal:
        cor_new[0, 0] = 0.5 * (cor[0, 1] + cor[1, 0])
        cor_new[n_dim - 1, n_dim - 1] = 0.5 * (
            cor[n_dim - 1, n_dim - 2] + cor[n_dim - 2, n_dim - 1]
        )

        for i in range(1, n_dim - 1):
            cor_new[i, i] = 0.25 * (
                cor[i, i - 1] + cor[i, i + 1] + cor[i - 1, i] + cor[i + 1, i]
            )

    cor_new = gaussian_filter(cor_new, sigma, mode="nearest")

    if exclude_diagonal:
        for i in range(n_dim):
            cor_new[i, i] = cor[i, i]

    return cor_new


def jackknife_resampling(
    f,
    table_l,
    table_r=None,
    table_l_2=None,
    table_r_2=None,
    njobs=1,
    backend="threading",
    inner_threads=1,
    progress=False,
    **kwargs,
):
    """Compute the covariance of a function from jackknife re-sampling.

    Parameters
    ----------
    f : function
        Function that returns a result for which we want to have uncertainties.
        The function must take exactly one positional argument, the lens table.
        Additionally, it can have several additional keyword arguments.
    table_l : astropy.table.Table
        Precompute results for the lenses. The catalog must have jackknife
        regions assigned to it.
    table_r : optional, astropy.table.Table, optional
        Precompute results for random lenses. The input function must accept
        the random lens table via the `table_r` keyword argument. Default
        is None.
    table_l_2 : optional, astropy.table.Table
        Precompute results for a second set of lenses.The input function must
        accept the second lens table via the `table_l_2` keyword argument.
        Default is None.
    table_r_2 : optional, astropy.table.Table, optional
        Precompute results for a second set of random lenses. The input
        function must accept the second random lens table via the `table_r_2`
        keyword argument. Default is None.
    njobs : int, optional
        Number of parallel jobs. Default is 1 (no parallelism).
    backend : {"threading", "loky"}, optional
        joblib backend. "loky" uses separate processes (more robust against
        thread-unsafe code, but tables are pickled to the workers).
    inner_threads : int, optional
        Max threads for BLAS/OpenMP pools inside each worker. Default is 1,
        which avoids oversubscription.
    progress : bool, optional
        Show a tqdm progress bar. Default is False.
    kwargs : dict
        Additional keyword arguments to be passed to the function.

    Returns
    -------
    cov : numpy.ndarray
        Covariance matrix of the result derived from jackknife re-sampling.

    """

    def _sample(field_jk):
        mask_l = table_l["field_jk"] != field_jk
        kw = kwargs.copy()  # avoid mutation across iterations/workers

        for name, table in zip(
            ["table_r", "table_l_2", "table_r_2"], [table_r, table_l_2, table_r_2]
        ):
            if table is not None:
                kw[name] = table[table["field_jk"] != field_jk]

        if kw.get("dnf"):
            kw0 = kw.copy()
            kw0.pop("dnf", None)
            observable = f(table_l[mask_l], **kw0, return_table=True)
            boost = get_boost(
                table_l[mask_l], kw.get("table_r", None), rp=observable["rp"]
            )
            return observable["ds"] * boost
        else:
            return f(table_l[mask_l], **kw)

    fields = np.unique(table_l["field_jk"])
    pbar_kw = dict(total=len(fields), desc="Jackknife fields", disable=not progress)

    if njobs == 1:
        samples = [_sample(fj) for fj in tqdm(fields, **pbar_kw)]
    else:
        with Parallel(
            n_jobs=njobs,
            backend=backend,
            return_as="generator",
            inner_max_num_threads=inner_threads if backend == "loky" else None,
        ) as parallel:
            if backend == "threading":
                with threadpool_limits(limits=inner_threads):
                    samples = list(
                        tqdm(parallel(delayed(_sample)(fj) for fj in fields), **pbar_kw)
                    )
            else:
                samples = list(
                    tqdm(parallel(delayed(_sample)(fj) for fj in fields), **pbar_kw)
                )

    return (len(fields) - 1) * np.cov(np.array(samples), rowvar=False, ddof=0)


def jackknife_field_sizes(centers):
    """Characteristic angular size of each JK subregion, following the usage
    in Shirasaki et al. 2017 (jackknife covariance is trustworthy only for
    separations below this scale).

    Size is defined as the diameter of a circle with the same area as the
    subregion's exact spherical Voronoi cell: size = 2*sqrt(area/pi).
    This gives one number per field regardless of subregion shape, with no
    resolution parameter (unlike HEALPix pixel counting).

    Note: this uses the full Voronoi cell area, so subregions on the edge
    of the survey footprint (extending into unsurveyed sky) will read as
    larger than their true galaxy-covered extent. See the footprint-clipped
    version below if that matters for your case.
    """
    centers_unit = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    sv = SphericalVoronoi(centers_unit)
    sv.sort_vertices_of_regions()
    areas_sr = sv.calculate_areas()

    sizes_deg = np.degrees(2 * np.sqrt(areas_sr / np.pi))
    return sizes_deg

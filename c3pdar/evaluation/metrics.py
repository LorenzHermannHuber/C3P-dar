"""Raster, sampled-cloud and box metrics.

Clouds are (N,4): x, y, RCS [dBsm], Doppler [m/s]. GT outside the raster is
excluded before scoring. Undefined cloud scores are NaN when either side is empty.
Point-cloud metrics include RadarGen reference columns (radargen_<key>);
summaries report both implementations and their mean absolute differences.
"""

import math
from itertools import chain

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from ..data.preprocessed_dataset import FOREGROUND_CLASSES
from . import radargen

REFERENCE = "radargen_"
# Scores printed by scripts/evaluate.py; CSV tables retain all metrics.
HEADLINE = (
    "gt_count", "generated_count", "count_abs_error",
    "chamfer_distance_xy", "chamfer_distance_xy_generated_to_gt", "chamfer_distance_xy_gt_to_generated",
    "chamfer_distance_all_norm",
    "iou_th1", "iou_th1_precision", "iou_th1_recall",
    "distance_attr_precision", "distance_attr_recall", "distance_attr_f1",
    "pcl_mmd_xy", "pcl_mmd_rcs", "pcl_mmd_doppler",
    "rcs_mae_dense", "doppler_mae_dense", "rcs_mae_nn", "doppler_mae_nn", "ppp_total_count_abs_error",
    "ppp_nll", "ppp_nll_spatial", "ppp_nll_count",
    "box_hit_rate", "false_positive_boxes", "box_chamfer_distance_xy", "box_num_points_similarity",
    "box_ppp_hit_probability",
    *(f"invariant_mmd_xy_{category}" for category in FOREGROUND_CLASSES),
)
MMD_COLUMNS = (("xy", slice(0, 2)), ("rcs", slice(2, 3)), ("doppler", slice(3, 4)))


def _reference(scores):
    return {REFERENCE + k: v for k, v in scores.items()}


def inside_raster(gt, point_limit):
    """Return GT detections within the raster and the number dropped.

    Applied before scoring to both implementations; points outside cannot be generated."""
    inside = (np.abs(gt[:, :2]) <= point_limit).all(1)
    return gt[inside], int((~inside).sum())


def raster_metrics(raster, gt, boxes, nll_floor=1e-3):
    """Scores of the raster itself, free of sampling noise: the frame row and one row per box.

    ``ppp_expected_count`` is the expected count of the cells whose centers lie in the box and
    ``ppp_hit_probability`` = P(at least one point in the box) = 1 - exp(-expected count).
    """
    rows, cols = raster.cells(gt[:, :2])
    row = {**ppp_nll(raster, rows, cols, nll_floor), **field_metrics(raster, gt, rows, cols)}
    box_rows = []
    for box in boxes:
        expected, observed = expected_box_count(raster, box), int(box_local(gt, box)[1].sum())
        box_rows.append(dict(ppp_expected_count=expected, ppp_expected_count_abs_error=abs(expected - observed),
                             ppp_hit_probability=float(-np.expm1(-expected)) if observed else np.nan))
    return row, box_rows


def ppp_nll(raster, rows, cols, floor=1e-3):
    """Negative log-likelihood of the GT detections in the cells ``rows, cols`` under the raster's PPP.

    With expected count m_c in a cell of area a, total L = sum m_c, intensity l = m_c / a per m^2 and
    spatial density p = l / L, the NLL of n detections x_i splits into count and position:

        NLL = L - sum_i log l(x_i) = [L - n log L + log n!] + n [-1/n sum_i log p(x_i)] - log n!

    ``ppp_nll`` = NLL / n (nats per GT point), ``ppp_nll_count`` = the first bracket = -log Poisson(n; L),
    ``ppp_nll_spatial`` = the second (nats per point). Densities are per m^2, so rasters of different
    resolution and shift compare. Our training loss per point (PPPLoss) is ppp_nll - log a without floor.

    The floor mixes p with ``floor`` of the uniform density, so a cell without mass (RadarGen's truncated
    splats) costs a finite amount; ``ppp_zero_intensity_count`` counts GT detections in such cells.
    Changes the NLL by at most -log(1 - floor) per point where p > 0.
    """
    masses = raster.masses.numpy()
    total, n = float(masses.sum()), len(rows)
    at_gt = masses[rows, cols]
    density = ((1 - floor) * at_gt + floor * total / masses.size) / total / np.prod(raster.cell_size)
    count = total - (n * math.log(total) if n else 0.0) + math.lgamma(n + 1)
    spatial = float(-np.log(density).mean()) if n else np.nan
    return dict(ppp_nll=(count - math.lgamma(n + 1)) / n + spatial if n else np.nan, ppp_nll_count=count,
                ppp_nll_spatial=spatial, ppp_zero_intensity_count=int((at_gt == 0).sum()))


def sampled_metrics(points, gt, boxes, normalization, reference_mmd, device):
    """Score one drawn (N,4) cloud against GT detections inside the raster.

    Return the frame row, box rows and box-local clouds for class MMD.
    Undefined cloud scores are NaN for both implementations when either cloud is empty.
    Summary means skip NaNs and report their counts; inspect these alongside count errors
    and empty_generated_draws."""
    row = dict(generated_count=len(points), count_abs_error=abs(len(points) - len(gt)))
    row.update(cloud_metrics(points, gt, normalization, device))
    row.update(_reference(radargen.cloud_scores(points, gt, normalization, reference_mmd, device)))
    return row, *box_metrics(points, gt, boxes, normalization, device)


def cloud_metrics(points, gt, normalization, device):
    return {**chamfer_distances(points, gt, normalization), **threshold_scores(points, gt),
            **matching_scores(points, gt), **cloud_mmd(points, gt, device), **nearest_mark_errors(points, gt)}


def nearest_mark_errors(points, gt):
    """Mean absolute RCS and Doppler error at each GT point's nearest generated xy.

    No distance cutoff is applied, so these errors include spatial mismatches.
    Equidistant neighbours may be chosen arbitrarily; duplicates within a cell share marks.
    Return NaN when either cloud is empty."""
    if not (len(points) and len(gt)):
        return dict.fromkeys(("rcs_mae_nn", "doppler_mae_nn"), np.nan)
    nearest = cKDTree(points[:, :2]).query(gt[:, :2])[1]
    rcs, doppler = np.abs(points[nearest, 2:] - gt[:, 2:]).mean(0)
    return dict(rcs_mae_nn=float(rcs), doppler_mae_nn=float(doppler))


def nearest_distances(source, target):
    """Euclidean nearest-neighbour distances, not squared distances."""
    return cKDTree(target).query(source)[0]


def normalized(cloud, normalization):
    """Scale xy and marks by their full dataset ranges, which set their relative weights."""
    n = normalization
    low = np.array([-n.coordinate_range, -n.coordinate_range, n.rcs_min, n.doppler_min])
    high = np.array([n.coordinate_range, n.coordinate_range, n.rcs_max, n.doppler_max])
    return (cloud - low) / (high - low)


def chamfer_distances(points, gt, normalization):
    """Mean of the two directional nearest-neighbour distances, plus each direction.

    Use xy in meters or all four normalized columns. Distances are Euclidean, not squared.
    Generated-to-GT measures excess points; GT-to-generated measures missing coverage.
    Unlike RadarGen's box scores, retain float64 coordinates. Empty clouds yield NaN."""
    scores = {}
    for name, a, b in (("xy", points[:, :2], gt[:, :2]),
                       ("all_norm", normalized(points, normalization), normalized(gt, normalization))):
        if len(a) and len(b):
            to_gt, to_generated = nearest_distances(a, b).mean(), nearest_distances(b, a).mean()
        else:
            to_gt = to_generated = np.nan
        scores[f"chamfer_distance_{name}"] = float((to_gt + to_generated) / 2)
        scores[f"chamfer_distance_{name}_generated_to_gt"] = float(to_gt)
        scores[f"chamfer_distance_{name}_gt_to_generated"] = float(to_generated)
    return scores


def threshold_scores(points, gt, threshold=1.0):
    """Nearest-neighbour precision, recall, F1 and IoU on xy with distance < threshold.

    IoU = PR / (P + R - PR); matches need not be one-to-one. Empty clouds yield NaN.
    Unlike RadarGen, precision and recall are named conventionally, distances are not
    square-rooted again, and the formula also applies below 1e-3. At threshold=1 m,
    the distance tests coincide."""
    if not (len(points) and len(gt)):
        return dict.fromkeys(("iou_th1", "iou_th1_precision", "iou_th1_recall", "iou_th1_f1"), np.nan)
    precision = float((nearest_distances(points[:, :2], gt[:, :2]) < threshold).mean())
    recall = float((nearest_distances(gt[:, :2], points[:, :2]) < threshold).mean())
    both = precision * recall
    return dict(iou_th1=both / (precision + recall - both) if both else 0.0, iou_th1_precision=precision,
                iou_th1_recall=recall, iou_th1_f1=2 * both / (precision + recall) if both else 0.0)


def matching_scores(points, gt, distance=1.0, rcs=8.0, doppler=2.5):
    """Precision, recall and F1 from maximum-cardinality one-to-one matching.

    Pairs must satisfy inclusive limits of distance=1 m, RCS=8 dBsm and Doppler=2.5 m/s.
    Use a sparse valid-pair graph instead of RadarGen's dense Hungarian assignment;
    distances do not break ties because only the match count enters the scores.
    Distances use float64 and denominators have no epsilon. Empty clouds yield NaN."""
    if not (len(points) and len(gt)):
        return dict.fromkeys(("distance_attr_recall", "distance_attr_precision", "distance_attr_f1"), np.nan)
    neighbours = cKDTree(gt[:, :2]).query_ball_tree(cKDTree(points[:, :2]), distance)
    rows = np.repeat(np.arange(len(gt)), [len(n) for n in neighbours])
    cols = np.fromiter(chain.from_iterable(neighbours), dtype=np.int64, count=len(rows))
    valid = (np.abs(gt[rows, 2] - points[cols, 2]) <= rcs) & (np.abs(gt[rows, 3] - points[cols, 3]) <= doppler)
    graph = csr_matrix((np.ones(int(valid.sum())), (rows[valid], cols[valid])), shape=(len(gt), len(points)))
    matched = int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())
    recall, precision = matched / len(gt), matched / len(points)
    return dict(distance_attr_recall=recall, distance_attr_precision=precision,
                distance_attr_f1=2 * recall * precision / (recall + precision) if matched else 0.0)


def rbf_mmd(x, y, device):
    """Biased squared MMD with five Gaussian kernels (float64).

    Bandwidths are 2**(-2 ... 2) times the mean off-diagonal squared distance of the
    pooled samples. Diagonal kernel terms are included, so the estimate depends on
    sample count as well as distribution. The bandwidth is data-dependent per pair.
    Unlike RadarGen, inputs retain float64 precision and small negative results from
    rounding are returned unchanged."""
    z = torch.as_tensor(np.concatenate([x, y]), dtype=torch.float64, device=device)
    squared = torch.cdist(z, z).square_()
    bandwidth = squared.sum() / (len(z) ** 2 - len(z)) + torch.finfo(torch.float64).eps
    kernel = torch.zeros_like(squared)
    for power in range(-2, 3):
        kernel += torch.exp(-squared / (bandwidth * 2.0 ** power))
    n = len(x)
    return float(kernel[:n, :n].mean() - 2 * kernel[:n, n:].mean() + kernel[n:, n:].mean())


def cloud_mmd(points, gt, device):
    nonempty = len(points) and len(gt)
    return {f"pcl_mmd_{name}": rbf_mmd(points[:, columns], gt[:, columns], device) if nonempty else np.nan
            for name, columns in MMD_COLUMNS}


def field_metrics(raster, gt, rows, cols):
    """Expected count and mark errors at GT cells, without sampling.

    Each detection contributes to the mark MAE regardless of its cell's intensity.
    target_collision_count counts detections beyond the first in each occupied cell."""
    row = dict(target_collision_count=len(gt) - len(set(zip(rows.tolist(), cols.tolist()))))
    for column, name, mark in ((2, "rcs", raster.rcs), (3, "doppler", raster.doppler)):
        row[f"{name}_mae_dense"] = (float(np.abs(mark.numpy()[rows, cols] - gt[:, column]).mean())
                                   if len(gt) else np.nan)
    total = float(raster.masses.sum())
    return {**row, "ppp_expected_total_count": total, "ppp_total_count_abs_error": abs(total - len(gt))}


def box_local(cloud, box):
    """Return points in the box's bottom-face xy footprint, local coordinates and mask.

    Edges are included. As in RadarGen, membership uses the bottom face rather than
    the full vertical projection. Local xy uses the 3D center and R[:2, :2]; for tilted
    boxes this transform is not a pure planar rotation."""
    rotation, (width, length, height) = box.rotation_matrix, box.wlh
    half_edges = rotation[:2, :2] * [length / 2, width / 2]
    bottom = box.center[:2] - rotation[:2, 2] * height / 2
    inside = (np.abs(np.linalg.solve(half_edges, (cloud[:, :2] - bottom).T)) <= 1).all(0)
    local = (cloud[inside, :2] - box.center[:2]) @ rotation[:2, :2]
    return np.column_stack([local, cloud[inside, 2:]]), inside


def expected_box_count(raster, box):
    rows, cols = raster.cells(box.bottom_corners()[:2].T)
    rows, cols = np.arange(rows.min(), rows.max() + 1), np.arange(cols.min(), cols.max() + 1)
    inside = box_local(raster.centers(rows, cols), box)[1]
    return float(raster.masses.numpy()[np.ix_(rows, cols)].ravel()[inside].sum())


def box_scores(points, gt, box, normalization):
    """Score one box and return its GT and generated box-local clouds.

    A hit requires points on both sides; a miss has only GT, a false positive only
    generated points. Chamfer uses float64 world coordinates and is NaN without a hit.
    Count similarity is min/max, or 1 when both sides are empty, as in RadarGen."""
    (gt_local, gt_inside), (local, inside) = box_local(gt, box), box_local(points, box)
    n_gt, n_generated = len(gt_local), len(local)
    scores = dict(gt_count=n_gt, generated_count=n_generated, hit=int(n_gt > 0 and n_generated > 0),
                  false_negative=int(n_gt > 0 and n_generated == 0), false_positive=int(n_gt == 0 and n_generated > 0),
                  **chamfer_distances(points[inside], gt[gt_inside], normalization),
                  num_points_similarity=min(n_gt, n_generated) / max(n_gt, n_generated) if n_gt or n_generated else 1.0)
    return scores, {"gt": gt_local, "syn": local}


def box_metrics(points, gt, boxes, normalization, device):
    rows, clouds = [], {name: {"gt": [], "syn": []} for name in ("ours", "radargen")}
    for box in boxes:
        ours, local = box_scores(points, gt, box, normalization)
        reference, reference_local = radargen.box_scores(points, gt, box, normalization, device)
        rows.append(dict(annotation_token=box.token, category=box.name, **ours, **_reference(reference)))
        for name, sides in (("ours", local), ("radargen", reference_local)):
            for side, cloud in sides.items():
                clouds[name][side].append((box.name, cloud))
    return rows, clouds


def class_mmd(frame_clouds, device, classes=FOREGROUND_CLASSES, max_points=4000, seed=0):
    """Per-class MMD of box-local xy, RCS and Doppler pooled across all frames.

    frame_clouds contains {side: [(category, cloud), ...]} per frame. Each side is
    uniformly subsampled to max_points using seed; an empty side yields NaN.
    Unlike RadarGen's independent [::3][:200] frame selections, both sides use the
    same frame set before point subsampling."""
    rng = np.random.default_rng(seed)
    scores = {}
    for category in classes:
        sides = []
        for side in ("gt", "syn"):
            pooled = [cloud for clouds in frame_clouds for name, cloud in clouds[side]
                      if name.split(".")[-1] == category]
            cloud = np.vstack(pooled) if pooled else np.empty((0, 4))
            if len(cloud) > max_points:
                cloud = cloud[rng.choice(len(cloud), max_points, replace=False)]
            sides.append(cloud)
        gt, generated = sides
        for name, columns in MMD_COLUMNS:
            scores[f"invariant_mmd_{name}_{category}"] = (rbf_mmd(generated[:, columns], gt[:, columns], device)
                                                         if len(gt) and len(generated) else np.nan)
    return scores


def describe(table, prefix=""):
    """Mean, population std and NaN count for each numeric column.

    Means and stds skip NaNs. For columns with a radargen_ counterpart, also report
    the mean absolute difference over rows where both values are present."""
    summary = {}
    for column in table.select_dtypes("number"):
        reference = column.startswith(REFERENCE)
        name = REFERENCE * reference + prefix + column.removeprefix(REFERENCE)
        summary[f"{name}_mean"] = table[column].mean(skipna=True)
        summary[f"{name}_std"] = table[column].std(ddof=0, skipna=True)
        summary[f"{name}_nan_count"] = int(table[column].isna().sum())
    for column in table.select_dtypes("number"):
        if REFERENCE + column in table:
            summary[f"{prefix}{column}_radargen_mae"] = (table[column] - table[REFERENCE + column]).abs().mean()
    return summary


def summarize(frames, boxes, frame_clouds, device):
    """Aggregate over all frames and draws; summary-only RadarGen comparisons use absolute differences."""
    first = frames[frames.draw == 0]
    summary = dict(frames=len(first), draws=len(frames) // max(len(first), 1),
                   empty_gt_frames=int((first.gt_count == 0).sum()),
                   empty_generated_draws=int((frames.generated_count == 0).sum()))
    identity = ["index", "frame_index", "draw", "is_key_frame"]
    summary.update(describe(frames.drop(columns=identity, errors="ignore")))
    if "inference_seconds" in frames:
        summary["inference_seconds_median"] = frames["inference_seconds"].median()

    def total(key, rows=boxes):
        return int(rows[key].sum()) if key in rows else 0

    def hit_rate(name, rows=boxes):
        hits, misses = total(f"{name}hit", rows), total(f"{name}false_negative", rows)
        return hits / (hits + misses) if hits + misses else np.nan

    summary["evaluated_boxes"] = len(boxes)
    draws = [rows for _, rows in boxes.groupby("draw")] if len(boxes) else []
    for name in ("", REFERENCE):
        summary[f"{name}box_hit_rate"] = hit_rate(name)
        # Sample standard deviation across draws, not across individual boxes.
        summary[f"{name}box_hit_rate_std"] = pd.Series([hit_rate(name, rows) for rows in draws], dtype=float).std()
        summary[f"{name}false_positive_boxes"] = total(f"{name}false_positive")
    summary.update(describe(boxes.drop(columns=identity, errors="ignore"), "box_"))
    summary.update(class_mmd([clouds["ours"] for clouds in frame_clouds], device))
    summary.update(_reference(radargen.class_mmd([clouds["radargen"] for clouds in frame_clouds], device,
                                                 FOREGROUND_CLASSES)))
    for key in [k for k in summary if REFERENCE + k in summary and not k.endswith(("_mean", "_std", "_nan_count"))]:
        summary[f"{key}_radargen_mae"] = abs(summary[key] - summary[REFERENCE + key])
    return summary


def headline(summary):
    rows = {}
    for key in HEADLINE:
        stat = "_mean" if f"{key}_mean" in summary else ""
        rows[key] = dict(ours=summary.get(key + stat, np.nan), radargen=summary.get(REFERENCE + key + stat, np.nan),
                         mae=summary.get(f"{key}_radargen_mae", np.nan), nan=summary.get(f"{key}_nan_count", 0))
    return pd.DataFrame.from_dict(rows, orient="index")

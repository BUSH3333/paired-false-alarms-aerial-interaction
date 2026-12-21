import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'action_geometry_v1'))
from geometry import descriptors, quantiles_over_frames


def norm(x):
    return np.linalg.norm(x, axis=-1)


def part_series(clip):
    xy = np.where(clip[:, 2:3] > 0, clip[:, :2], np.nan).transpose(2, 0, 3, 1)
    shoulders = np.nanmean(xy[:, :, [0, 3]], axis=2)
    hips = np.nanmean(xy[:, :, [6, 9]], axis=2)
    length = norm(shoulders - hips)
    axis = (shoulders - hips) / np.where(length[..., None] > .05, length[..., None], np.nan)
    center = (hips + shoulders) / 2
    # Use torso length in the current view. The floor limits amplification of collapsed torsos.
    unit = np.clip(length, .4, 2.5)
    pair_unit = np.nanmean(unit, axis=1)
    channels = []

    def endpoints(values):
        flat = values.reshape(len(xy), -1)
        channels.extend([np.nanmin(flat, axis=1), np.nanmax(flat, axis=1)])

    for roots, mids, tips in [([0, 3], [1, 4], [2, 5]), ([6, 9], [7, 10], [8, 11])]:
        root, mid, tip = (xy[:, :, ix] for ix in [roots, mids, tips])
        limb = tip - root
        along = (limb * axis[:, :, None]).sum(-1)
        across = limb[..., 0] * axis[:, :, None, 1] - limb[..., 1] * axis[:, :, None, 0]
        for v in [norm(limb), along, np.abs(across), norm(tip - center[:, :, None])]:
            endpoints(v / unit[:, :, None])
        first, second = mid - root, tip - mid
        endpoints((first * second).sum(-1) / np.maximum(norm(first) * norm(second), .01))
        for region in [[0, 3], [6, 9], [2, 5], [8, 11]]:
            dist = norm(tip[:, :, :, None] - xy[:, ::-1, None, region])
            endpoints(dist / pair_unit[:, None, None, None])
        endpoints(norm(tip[:, :, 0] - tip[:, :, 1]) / unit)
    channels.append(norm(center[:, 0] - center[:, 1]) / pair_unit)
    return np.stack(channels, axis=-1)


def describe(clip):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        series = part_series(clip)
        blocks = [quantiles_over_frames(chunk).ravel() for chunk in [series, *np.array_split(series, 3)]]
        return descriptors(clip), np.concatenate(blocks), series


def responses(series):
    # Three zero-sum temporal contrasts at three dilations; NaNs prevent bridging missing endpoints.
    blocks = []
    for stride in [1, 2, 4]:
        past = series[:, :-2 * stride]
        mid = series[:, stride:-stride]
        future = series[:, 2 * stride:]
        blocks.extend([future - past, mid - (past + future) * .5, np.abs(future - mid) - np.abs(mid - past)])
    return blocks


def temporal_stats(series, thresholds=None):
    values, fitted = [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for i, block in enumerate(responses(series)):
            cut = np.nanquantile(block, [.25, .5, .75], axis=(0, 1)) if thresholds is None else thresholds[i]
            fitted.append(cut)
            valid = np.isfinite(block)
            support = valid.sum(1)
            ppv = ((block[:, None] > cut[None, :, None]) & valid[:, None]).sum(2) / np.maximum(support[:, None], 1)
            values.append(np.where(support[:, None] > 0, ppv, np.nan).reshape(len(block), -1))
            ordered = np.sort(block, axis=1)
            for fraction in [.1, .9]:
                pos = np.maximum(support - 1, 0) * fraction
                floor = pos.astype(int)
                lo = np.take_along_axis(ordered, floor[:, None], axis=1)[:, 0]
                hi = np.take_along_axis(ordered, np.ceil(pos).astype(int)[:, None], axis=1)[:, 0]
                values.append(lo + (hi - lo) * (pos - floor))
    return np.concatenate(values, axis=1), np.stack(fitted)

import warnings

import numpy as np


def lengths(vector):
    return np.linalg.norm(vector, axis=-1)


def quantiles_over_frames(values):
    ordered = np.sort(values, axis=0)
    count = np.isfinite(ordered).sum(axis=0)
    positions = np.array([.1, .5, .9])[:, None] * np.maximum(count - 1, 0)
    floor = positions.astype(int)
    columns = np.arange(values.shape[1])
    low = ordered[floor, columns]
    high = ordered[np.ceil(positions).astype(int), columns]
    return low + (high - low) * (positions - floor)


def descriptors(clip):
    # frame, person, joint, xy; NaN marks an unobserved joint.
    xy = clip[:, :2].transpose(2, 0, 3, 1).astype(np.float64)
    valid = clip[:, 2].transpose(1, 0, 2) > 0
    xy = np.where(valid[..., None], xy, np.nan)
    torso = xy[:, :, [0, 3, 6, 9]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmean(torso, axis=2)
        center[np.isfinite(torso[..., 0]).sum(2) < 2] = np.nan
        toward = center[:, ::-1] - center
        axis = toward / np.maximum(lengths(toward)[..., None], 0.05)
        offset = xy - center[:, :, None]
        toward_joint = (offset * axis[:, :, None]).sum(-1)
        # Joint labels stay explicit; pooling over people makes the frame invariant to slot order.
        per_person = [offset[..., 1], np.abs(offset[..., 0]), toward_joint,
                      lengths(xy - center[:, ::-1, None])]
        for root in [0, 3, 6, 9]:
            per_person.append(lengths(xy - xy[:, :, root:root + 1]))
        features = np.concatenate(per_person, axis=2)
        symmetric = [np.nanmin(features, axis=1), np.nanmax(features, axis=1)]
        for limb in [[2, 5], [8, 11]]:
            own = xy[:, :, limb]
            for region in [[0, 3], [6, 9], [2, 5], [8, 11]]:
                other = xy[:, ::-1, region]
                cross = lengths(own[:, :, :, None] - other[:, :, None])
                symmetric.append(np.nanmin(cross, axis=(1, 2, 3))[:, None])
        frame = np.concatenate(symmetric + [lengths(toward[:, :1])], axis=1)
        blocks = []
        for chunk in [frame, *np.array_split(frame, 3)]:
            blocks.extend(quantiles_over_frames(chunk))
        blocks.append(np.nanmedian(np.abs(np.diff(frame, axis=0)), axis=0))
        return np.concatenate(blocks)


def distance(left, right):
    return np.maximum(np.sum(left**2, axis=1)[:, None] + np.sum(right**2, axis=1)
                      - 2 * left @ right.T, 0) / left.shape[1]


def transform(values, median, scale):
    filled = np.where(np.isfinite(values), values, median)
    return np.clip((filled - median) / scale, -5, 5)


def fit_geometry(x, y):
    values = np.stack([descriptors(clip) for clip in x])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(values, axis=0))
        quartiles = np.nanquantile(values, [.25, .75], axis=0)
    scale = np.maximum(np.nan_to_num(quartiles[1] - quartiles[0]), 0.1)
    train = transform(values, median, scale)
    squared_dist = distance(train, train)
    bandwidth = max(np.median(squared_dist[np.triu_indices(len(train), 1)]), 1e-6)
    kernel = np.exp(-squared_dist / bandwidth)
    dual = np.linalg.solve(kernel + 0.05 * np.eye(len(y)), np.eye(6)[y])
    return dict(median=median, scale=scale, train=train, bandwidth=bandwidth, dual=dual)


def geometry_scores(x, model):
    values = np.stack([descriptors(clip) for clip in x])
    encoded = transform(values, model['median'], model['scale'])
    return np.exp(-distance(encoded, model['train']) / model['bandwidth']) @ model['dual']

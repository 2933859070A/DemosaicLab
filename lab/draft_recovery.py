"""Conservative recovery for unresolved annotation frames. No learned weights."""
from bisect import bisect_left, bisect_right
from collections import defaultdict

import cv2
import numpy as np

from lab.roi_shapes import _map_shape, mask_for, track_shape

MAX_BRACKET = 48  # Maximum distance between confirmed anchors for a draft.
MAX_FRAME_BYTES = 128 * 1024 * 1024  # Bound the grayscale bracket cache.
MIN_AGREEMENT = 0.80


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def reacquire_shape(previous, current, shape):
    """Retry a difficult step with wider, scale/rotation-invariant SIFT matches.

    Require mutual descriptor matches, a spatially supported transform and
    aligned texture. A weak or ambiguous retry leaves an editable draft.
    """
    if shape is None or previous.shape != current.shape or not hasattr(cv2, 'SIFT_create'):
        return None
    old, new = _gray(previous), _gray(current)
    height, width = old.shape
    mask = mask_for(shape, height, width)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 18:
        return None
    radius = min(300, max(48, round(1.35 * max(w, h))))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    region = np.s_[y0:y+h+radius, x0:x+w+radius]
    a, b = old[region], new[region]
    if a.size > 2_200_000:
        return None
    core = cv2.erode(mask[region], np.ones((5, 5), np.uint8))
    sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.022)
    p, d = sift.detectAndCompute(a, core)
    q, e = sift.detectAndCompute(b, None)
    if d is None or e is None or min(len(d), len(e)) < 7:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def unique(first, second):
        return {row[0].queryIdx: row[0].trainIdx for row in matcher.knnMatch(first, second, k=2)
                if len(row) == 2 and row[0].distance < 0.76 * row[1].distance}

    fwd, back = unique(d, e), unique(e, d)
    matches = [(i, j) for i, j in fwd.items() if back.get(j) == i]
    if len(matches) < 7:
        return None
    src = np.float32([p[i].pt for i, _ in matches])
    dst = np.float32([q[j].pt for _, j in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None
    support = src[inliers.ravel() != 0]
    if len(support) < max(7, len(matches) * 0.68) or np.any(np.ptp(support, axis=0) < [w * 0.24, h * 0.24]):
        return None
    linear = matrix[:, :2]
    scale = np.hypot(*linear[:, 0])
    angle = abs(np.degrees(np.arctan2(linear[1, 0], linear[0, 0])))
    if not 0.65 <= scale <= 1.55 or angle > 60:
        return None
    yy, xx = y-y0, x-x0
    remap = matrix.copy()
    remap[:, 2] += linear @ [xx, yy]
    aligned = cv2.warpAffine(b, remap, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    selected = core[yy:yy+h, xx:xx+w] != 0
    template = a[yy:yy+h, xx:xx+w]
    scores = []
    for row in range(4):
        for col in range(4):
            sl = np.s_[row*h//4:(row+1)*h//4, col*w//4:(col+1)*w//4]
            m = selected[sl]
            if m.sum() < 16:
                continue
            p0, p1 = template[sl][m].astype(np.float32), aligned[sl][m].astype(np.float32)
            p0 -= p0.mean()
            p1 -= p1.mean()
            norm = np.linalg.norm(p0)
            if norm > 5*np.sqrt(p0.size):
                scores.append(float(p0 @ p1 / max(1.0, norm*np.linalg.norm(p1))))
    if len(scores) < 4 or np.median(scores) < 0.72 or np.mean(np.array(scores) > 0.60) < 0.68:
        return None
    origin = np.array([x0, y0])
    matrix[:, 2] += origin - linear @ origin
    return _map_shape(shape, width, height, matrix, align_tol=0.003)


def _read_bracket(cap, left, right):
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != left and not cap.set(cv2.CAP_PROP_POS_FRAMES, left):
        return None
    frames, size = [], 0
    for _ in range(left, right+1):
        ok, frame = cap.read()
        if not ok:
            return None
        gray = _gray(frame)
        size += gray.nbytes
        if size > MAX_FRAME_BYTES or (frames and gray.shape != frames[0].shape):
            return None
        frames.append(gray)
    return frames


def _predict(frames, origin, end, shape, targets):
    step = 1 if end > origin else -1
    estimates = {}
    for i in range(origin+step, end+step, step):
        before, after = frames[i-step], frames[i]
        shape = track_shape(before, after, shape) or reacquire_shape(before, after, shape)
        if shape is None:
            break
        if i in targets:
            estimates[i] = shape
    return estimates


def fill_drafts(source, start, end, keys, drafts, absent=()):
    """Resolve only draft frames with agreeing image tracks from confirmed anchors.

    Do not overwrite a key or cross an explicit no-target frame. Large gaps,
    failed decoding, one-sided evidence or different masks stay unresolved.
    """
    empty = set(absent)
    anchors = sorted(i for i, s in keys.items() if s and start <= i <= end and i not in empty and i not in drafts)
    barriers = sorted(empty)
    groups = defaultdict(set)
    for i in drafts:
        if not start <= i <= end or i in empty or i in keys:
            continue
        k = bisect_left(anchors, i)
        if 0 < k < len(anchors):
            left, right = anchors[k-1], anchors[k]
            if right-left <= MAX_BRACKET and bisect_right(barriers, left) == bisect_left(barriers, right):
                groups[left, right].add(i-left)
    if not groups:
        return {}
    cap = cv2.VideoCapture(str(source))
    recovered = {}
    try:
        if not cap.isOpened():
            raise ValueError('无法打开原片，草稿未修改。')
        for (left, right), offsets in sorted(groups.items()):
            frames = _read_bracket(cap, left, right)
            if frames is None:
                continue
            n = right-left
            forward = _predict(frames, 0, max(offsets), keys[left], offsets)
            if not forward:
                continue
            backward = _predict(frames, n, min(forward), keys[right], set(forward))
            h, w = frames[0].shape
            for index, first in forward.items():
                second = backward.get(index)
                if second is None:
                    continue
                a, b = mask_for(first, h, w) != 0, mask_for(second, h, w) != 0
                union = np.count_nonzero(a | b)
                if union and np.count_nonzero(a & b) / union >= MIN_AGREEMENT:
                    recovered[left+index] = first if index*2 <= n else second
    finally:
        cap.release()
    return recovered

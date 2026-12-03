"""Pixel-inclusive ROI geometry, masked degradation and conservative translation tracking."""
from bisect import bisect_right

import cv2
import numpy as np

from lab.controlled_pairs import degrade


def _points(shape):
    points = np.asarray(shape['points'], dtype=np.float64)
    kind = shape['kind']
    if (kind not in ('rect', 'ellipse', 'poly') or points.ndim != 2
            or points.shape[1] != 2 or not np.isfinite(points).all()
            or (len(points) < 3 if kind == 'poly' else len(points) != 2)):
        raise ValueError('Invalid ROI shape')
    if kind != 'poly':
        points = np.sort(points, axis=0)
    return points


def _pack(kind, points):
    return {'kind': kind, 'points': np.rint(points).astype(int).tolist()}


def _outline(kind, p):
    if kind == 'poly':
        return p
    (x,y),(r,b) = p
    if kind == 'rect':
        return np.array([[x,y],[r,y],[r,b],[x,b]])
    angles = np.arange(32) * (2*np.pi/32)
    return (p[0]+p[1])/2 + (p[1]-p[0])/2*np.column_stack((np.cos(angles),np.sin(angles)))


def _resample_outline(points, count=64):
    points = np.asarray(points, dtype=np.float64)
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(lengths.sum())
    if total < 1e-6:
        raise ValueError('ROI outline collapsed')
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    samples = np.linspace(0, total, int(count), endpoint=False)
    result = []
    segment = 0
    for value in samples:
        while segment + 1 < len(cumulative) - 1 and cumulative[segment + 1] < value:
            segment += 1
        span = max(1e-9, lengths[segment])
        ratio = (value - cumulative[segment]) / span
        result.append(closed[segment] * (1-ratio) + closed[segment+1] * ratio)
    return np.asarray(result)


def blend_shapes(first, second, amount, width, height, points=64):
    """Blend tracked ROI outlines with cyclic/reverse alignment; return a polygon."""
    try:
        amount = float(amount)
        if not 0 <= amount <= 1:
            return None
        a = _resample_outline(_outline(first['kind'], _points(first)), points)
        b = _resample_outline(_outline(second['kind'], _points(second)), points)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    # Align vertex phase and winding so polygon vertices describe corresponding
    # parts of the contour rather than crossing during the blend.
    options = []
    for candidate in (b, b[::-1]):
        for shift in range(len(candidate)):
            aligned = np.roll(candidate, shift, axis=0)
            options.append((float(np.mean(np.sum((a-aligned)**2, axis=1))), aligned))
    b = min(options, key=lambda item: item[0])[1]
    mixed = a * (1-amount) + b * amount
    if not np.isfinite(mixed).all() or np.any(mixed < 0) or np.any(mixed > [width-1, height-1]):
        return None
    result = _pack('poly', mixed)
    if abs(cv2.contourArea(np.asarray(result['points'], np.int32))) < 1:
        return None
    return result


def shapes_consistent(first, second, width, height, min_iou=0.12, max_center_fraction=0.45, max_scale_ratio=2.5):
    """Reject bidirectional predictions that likely describe different objects."""
    try:
        a = mask_for(first, height, width) > 0
        b = mask_for(second, height, width) > 0
        area_a, area_b = int(a.sum()), int(b.sum())
        if not area_a or not area_b:
            return False
        inter = int(np.count_nonzero(a & b))
        union = area_a + area_b - inter
        iou = inter / max(1, union)
        ys_a, xs_a = np.where(a); ys_b, xs_b = np.where(b)
        center_a = np.array([xs_a.mean(), ys_a.mean()])
        center_b = np.array([xs_b.mean(), ys_b.mean()])
        diag = max(1.0, np.hypot(width, height))
        center_delta = float(np.linalg.norm(center_a-center_b)) / diag
        scale_ratio = max(area_a, area_b) / min(area_a, area_b)
        return iou >= min_iou and center_delta <= max_center_fraction and scale_ratio <= max_scale_ratio
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def _map_shape(shape, w, h, matrix, align_tol=1e-9):
    p = _points(shape); kind = shape['kind']; linear = matrix[:,:2]
    # Even 90-degree turns convert: stable vertex identities matter on later frames.
    if kind != 'poly' and (max(abs(linear[0,1]),abs(linear[1,0])) > align_tol or min(linear.diagonal()) < 0):
        p = _outline(kind,p); kind = 'poly'
    pts = p @ linear.T + matrix[:,2]
    if not np.isfinite(pts).all() or np.any(pts < -1e-8) or np.any(pts > [w-1+1e-8,h-1+1e-8]):
        return None
    out = _pack(kind,pts); pixels = np.asarray(out['points'],np.int32)
    if (kind=='poly' and abs(cv2.contourArea(pixels))<.5) or (kind!='poly' and np.any(pixels[1]<=pixels[0])):
        return None
    return out


def transform_shape(shape, w, h, dx=0, dy=0, scale=1, angle=0):
    """Return a new shape, or None for invalid, out-of-bounds or collapsed geometry.

    Translate in original pixels after scaling and clockwise rotation (degrees)
    around the source bounding-box centre. All pixel centres must stay within
    [0,w-1] x [0,h-1]; no clipping. No mutation. Rotated rect/ellipse are
    represented as 4/32 polygon vertices in the existing exporter schema.
    """
    if shape is None or not np.isfinite([w,h,dx,dy,scale,angle]).all() or min(w,h,scale)<=0:
        return None
    try:
        p = _points(shape)
    except (KeyError,TypeError,ValueError):
        return None
    mid=(p.min(axis=0)+p.max(axis=0))/2
    theta=np.deg2rad(angle%360); c,s=np.cos(theta)*scale,np.sin(theta)*scale
    linear=np.array([[c,-s],[s,c]])
    return _map_shape(shape,w,h,np.column_stack((linear,mid+[dx,dy]-linear@mid)))


def adjust_shape(shape, w, h, steps, rotate):
    """Wheel edit in image coordinates. Reposition to fit, never clip vertices."""
    try:
        p = _points(shape)
        steps = float(steps)
        limit = np.array([w-1, h-1], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (not np.isfinite(steps) or not steps or not np.isfinite(limit).all()
            or np.any(limit < 1) or np.any(p < 0) or np.any(p > limit)):
        return None
    kind = shape['kind']
    mid = (p.min(axis=0) + p.max(axis=0))/2
    span = np.ptp(p, axis=0)
    if rotate:
        angle = np.deg2rad((steps % 72)*5)
        c, s = np.cos(angle), np.sin(angle)
        pts = (_outline(kind, p)-mid) @ np.array([[c, s], [-s, c]]) + mid
        kind = 'poly'
    else:
        longest = span.max()
        if longest <= 0:
            return None
        # Small ROIs must change by at least one pixel on their longest axis.
        factor = 1.1 ** np.clip(steps, -512, 512)
        if steps > 0:
            capacity = np.min(limit[span > 0]/span[span > 0])
            factor = min(capacity, max(factor, 1+1/longest))
        else:
            factor = max(1/longest, min(factor, 1-1/longest))
        pts = (p-mid)*factor + mid
    low, high = pts.min(axis=0), pts.max(axis=0)
    if np.any(high-low > limit+1e-8):
        return None
    shift = np.maximum(-low, np.minimum(0, limit-high))
    pixels = np.floor(pts+shift+0.5+1e-9).astype(np.int32)
    if kind == 'poly':
        if abs(cv2.contourArea(pixels)) < .5:
            return None
    elif np.any(pixels[1] <= pixels[0]):
        return None
    if (kind == shape['kind'] and np.array_equal(pixels, p)) or (rotate and steps % 72 == 0):
        return None
    return {'kind': kind, 'points': pixels.tolist()}


def keyframe_span(left, right, start, end):
    """Interpolate the open interval without changing either endpoint."""
    if end <= start + 1:
        return {}
    if left['kind'] == right['kind'] and left['kind'] != 'poly':
        a, b, kind = _points(left), _points(right), left['kind']
    else:
        def sample(shape):
            p = _outline(shape['kind'], _points(shape))
            p = p[np.any(p != np.roll(p, 1, axis=0), axis=1)]
            if len(p) < 3 or abs(cv2.contourArea(p.astype(np.float32))) < .5:
                raise ValueError('端点轮廓没有有效面积。')
            if cv2.contourArea(p.astype(np.float32), oriented=True) < 0:
                p = p[::-1]
            p = np.roll(p, -np.lexsort((p[:,0],p[:,1]))[0], axis=0)
            p = np.vstack((p,p[0]))
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            t = np.arange(128)*arc[-1]/128
            return np.column_stack([np.interp(t,arc,v) for v in p.T])
        a, b, kind = sample(left), sample(right), 'poly'
        # Choose the cyclic alignment on centred contours, independent of translation.
        u, v = a-a.mean(axis=0), b-b.mean(axis=0)
        shift = min(range(len(b)), key=lambda k: np.square(u-np.roll(v,k,axis=0)).sum())
        b = np.roll(b,shift,axis=0)
    result = {}
    for i in range(start+1,end):
        p = np.rint(a+(b-a)*((i-start)/(end-start))).astype(np.int32)
        if kind == 'poly':
            p = cv2.approxPolyDP(p,.45,True).reshape(-1,2)
            if len(p)<3 or abs(cv2.contourArea(p))<.5:
                raise ValueError('中间轮廓在像素网格上没有有效面积，请缩短区间。')
        result[i] = {'kind':kind,'points':p.tolist()}
    return result


def shape_at(keys, i, breaks=()):
    """Interpolate within a segment; after a break wait for its first key."""
    if i in keys:
        return keys[i]
    if breaks:
        lo = max((cut for cut in breaks if cut <= i), default=None)
        hi = min((cut for cut in breaks if cut > i), default=None)
        keys = {t: s for t, s in keys.items() if (lo is None or t >= lo) and (hi is None or t < hi)}
        if lo is not None and not any(t <= i for t in keys):
            return None
    if not keys:
        return None
    times = sorted(keys)
    split = bisect_right(times, i)
    left, right = times[max(0, split-1)], times[min(len(times)-1, split)]
    a, b = keys[left], keys[right]
    p = _points(a)
    if left != right and a['kind'] == b['kind'] and len(p) == len(b['points']):
        p = p + (_points(b)-p) * ((i-left)/(right-left))
    return _pack(a['kind'], p)


def mask_for(shape, h, w):
    """Return a clipped binary uint8 raster (0 or 255); vertices are inclusive."""
    mask = np.zeros((h, w), np.uint8)
    if shape is None or not mask.size:
        return mask
    p = np.rint(_points(shape)).astype(np.int32)
    kind = shape['kind']
    if kind == 'poly':
        cv2.fillPoly(mask, [p], 255)
    elif kind == 'rect':
        cv2.rectangle(mask, tuple(p[0]), tuple(p[1]), 255, cv2.FILLED)
    else:
        # Use pixel centres and inclusive pixel extents, including 1-pixel ellipses.
        (x,y),(r,b) = p.tolist()
        x0,y0,x1,y1 = max(0,x),max(0,y),min(w,r+1),min(h,b+1)
        if x0<x1 and y0<y1:
            yy,xx = np.ogrid[y0:y1, x0:x1]
            mask[y0:y1,x0:x1] = 255 * (((2*xx-x-r)/(r-x+1))**2 + ((2*yy-y-b)/(b-y+1))**2 <= 1)
    return mask


def apply_shape(img, shape, block, sigma):
    """Degrade the enclosing patch, writing only the selected shape."""
    mask = mask_for(shape, *img.shape[:2]); out = img.copy()
    x,y,w,h = cv2.boundingRect(mask)
    if w and h:
        roi = img[y:y+h,x:x+w]
        patch = degrade(roi,(0,0,w,h),block,sigma)
        inside = mask[y:y+h,x:x+w] != 0
        out[y:y+h,x:x+w][inside] = patch[inside]
    return out


def _gray_roi(img, shape):
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = mask_for(shape, *gray.shape[:2])
    x, y, w, h = cv2.boundingRect(mask)
    return gray, mask, x, y, w, h


def _score(search, template, mask):
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return None
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    scores[~np.isfinite(scores)] = -1
    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    best = float(scores[iy, ix])
    scores[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = -1
    return best, float(scores.max()), int(ix), int(iy)


def _flow_candidate(a, b, mask, bounds, shape):
    """Recover local similarity motion; verify its support *and* appearance."""
    x,y,w,h = bounds
    # Keep pyramid and corner work local, even for a small ROI on a 4K frame.
    margin = max(32, min(144, max(w,h)))
    x0, y0 = max(0,x-margin), max(0,y-margin)
    sl = np.s_[y0:y+h+margin,x0:x+w+margin]
    old, new, selected = a[sl], b[sl], mask[sl]
    # Avoid corners that actually describe the background just outside the ROI.
    core = cv2.erode(selected, np.ones((5,5),np.uint8))
    pts = cv2.goodFeaturesToTrack(old, 140, 0.007, max(3, min(w,h)/24), mask=core)
    if pts is None or len(pts)<6: return None
    lk = dict(winSize=(19,19),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,0.015))
    for level in (2,1,0):
        lk['maxLevel']=level
        f,st,_ = cv2.calcOpticalFlowPyrLK(old,new,pts,None,**lk)
        if f is None: continue
        back,bs,_ = cv2.calcOpticalFlowPyrLK(new,old,f,None,**lk)
        if back is None: continue
        ok = st.ravel().astype(bool) & bs.ravel().astype(bool) & (np.linalg.norm(back[:,0]-pts[:,0],axis=1)<1.3)
        p,q = pts[ok,0], f[ok,0]
        if len(p)>=max(6,len(pts)*.30): break
    else: return None
    def candidate(T, ins, affine):
        if T is None or ins is None or not np.isfinite(T).all(): return None
        pts_in = p[ins.ravel()!=0]
        if len(pts_in)<max(12 if affine else 6,len(p)*(.70 if affine else .62)): return None
        if np.any(np.ptp(pts_in,axis=0)<[w*.24,h*.24]): return None
        if affine and cv2.contourArea(cv2.convexHull(pts_in)) < .20*w*h: return None
        A=T[:,:2]; stretch=np.linalg.svd(A,compute_uv=False)
        if np.linalg.det(A)<=0 or stretch[-1]<.72 or stretch[0]>1.38 or stretch[0]/stretch[-1]>1.55: return None
        if abs(np.degrees(np.arctan2(A[1,0]-A[0,1],A[0,0]+A[1,1])))>40: return None
        # Forward prediction must reconstruct texture over most of the selected area.
        remap=T.copy(); remap[:,2]+=A@[x-x0,y-y0]
        aligned=cv2.warpAffine(new,remap,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        scores=[]
        for t,v,m in tiles:
            z=aligned[t][m].astype(np.float32); z-=z.mean()
            scores.append(float(v@z/max(1,np.linalg.norm(z))))
        if len(scores)<3 or np.median(scores)<.68 or np.mean(np.array(scores)>.56)<.62: return None
        origin=np.array([x0,y0]); global_T=T.copy(); global_T[:,2]+=origin-A@origin
        out=_map_shape(shape,a.shape[1],a.shape[0],global_T,align_tol=.003)
        if out is None: return None
        err=float(np.median(np.linalg.norm(p@A.T+T[:,2]-q,axis=1)))
        return out,err,float(np.median(scores))

    roi=old[y-y0:y-y0+h,x-x0:x-x0+w]; valid=core[y-y0:y-y0+h,x-x0:x-x0+w]!=0
    tiles=[]; grid=5 if min(w,h)>=40 else 3
    for i in range(grid):
        for j in range(grid):
            t=np.s_[i*h//grid:(i+1)*h//grid,j*w//grid:(j+1)*w//grid]; m=valid[t]
            if m.sum()<12: continue
            v=roi[t][m].astype(np.float32); v-=v.mean(); norm=np.linalg.norm(v)
            if norm>=4*np.sqrt(len(v)): tiles.append((t,v/norm,m))
    opts=dict(method=cv2.RANSAC,ransacReprojThreshold=2.1,maxIters=400,confidence=.99)
    S,si=cv2.estimateAffinePartial2D(p,q,**opts); simple=candidate(S,si,False)
    if len(p)>=12:
        F,fi=cv2.estimateAffine2D(p,q,**opts)
        if F is not None and np.isfinite(F).all():
            sv=np.linalg.svd(F[:,:2],compute_uv=False)
            # Do not fit anisotropy to noise in an essentially rigid step.
            if sv[0]-sv[-1]>.035:
                full=candidate(F,fi,True)
                if full is not None and (simple is None or
                        (full[1]+.12<.85*simple[1] and full[2]>=simple[2]+.015)):
                    return full[0]
    return simple[0] if simple is not None else None


def _template_track(prev, next, shape):
    """Match the previous selection's pixel texture in the next frame.

    A few scales are tried so a target that moved slightly closer or further
    away is still followed.  Returns ``None`` whenever the match is weak or
    ambiguous, so callers never silently record a wrong box.
    """
    if shape is None or prev is None or next is None or prev.shape != next.shape:
        return None
    a, mask, x, y, w, h = _gray_roi(prev, shape)
    if min(w, h) < 5:
        return None
    template = a[y:y+h, x:x+w]
    selected = (mask[y:y+h, x:x+w] != 0).astype(np.uint8)
    if selected.sum() == 0 or np.std(template[selected != 0]) < 4:
        return None

    b = next if next.ndim == 2 else cv2.cvtColor(next, cv2.COLOR_BGR2GRAY)
    H, W = b.shape
    radius = min(200, max(18, round(max(w, h) * (1.05 if shape.get('kind') == 'poly' else 0.7))))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    search = b[y0:min(H, y + h + radius), x0:min(W, x + w + radius)]

    best = None
    for scale in (1.0, 0.93, 1.08, 0.86, 1.16):
        if scale == 1.0:
            tpl, msk = template, selected
        else:
            tw, th = max(3, round(w * scale)), max(3, round(h * scale))
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            tpl = cv2.resize(template, (tw, th), interpolation=interp)
            msk = cv2.resize(selected, (tw, th), interpolation=cv2.INTER_NEAREST)
        if msk.sum() == 0:
            continue
        hit = _score(search, tpl, msk)
        if hit is None:
            continue
        score, second, ix, iy = hit
        margin = score - second
        min_score = 0.58 if shape.get('kind') == 'poly' else 0.70
        min_margin = 0.018 if shape.get('kind') == 'poly' else 0.03
        if score < min_score or margin < min_margin:
            continue
        rank = score + 0.5 * margin
        if best is None or rank > best[0]:
            best = (rank, score, scale, x0 + ix, y0 + iy)

    if best is None:
        return None
    _, _, scale, px, py = best
    factor=np.array([max(1,round(w*scale)-1)/max(1,w-1), max(1,round(h*scale)-1)/max(1,h-1)])
    moved=(_points(shape)-[x,y])*factor+[px,py]
    if (moved < 0).any() or (moved[:, 0] > W - 1).any() or (moved[:, 1] > H - 1).any():
        return None
    return _pack(shape['kind'], moved)


def _orb_track(prev, next, shape):
    """Conservative feature fallback for non-rigid-looking short motion."""
    if not hasattr(cv2, 'ORB_create') or prev is None or next is None or prev.shape != next.shape:
        return None
    try:
        old, mask, x, y, w, h = _gray_roi(prev, shape)
        new = next if next.ndim == 2 else cv2.cvtColor(next, cv2.COLOR_BGR2GRAY)
        if min(w, h) < 18:
            return None
        margin = min(180, max(48, round(max(w, h) * .9)))
        x0, y0 = max(0, x-margin), max(0, y-margin)
        region = np.s_[y0:min(new.shape[0], y+h+margin), x0:min(new.shape[1], x+w+margin)]
        detector = cv2.ORB_create(nfeatures=900, fastThreshold=10)
        kp_a, des_a = detector.detectAndCompute(old[y:y+h, x:x+w], (mask[y:y+h, x:x+w] > 0).astype(np.uint8))
        kp_b, des_b = detector.detectAndCompute(new[region], None)
        if des_a is None or des_b is None or min(len(des_a), len(des_b)) < 8:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        forward = matcher.knnMatch(des_a, des_b, k=2)
        reverse = matcher.knnMatch(des_b, des_a, k=2)
        fwd = {m.queryIdx: m.trainIdx for row in forward if len(row) == 2 and row[0].distance < .72*row[1].distance for m in [row[0]]}
        rev = {m.queryIdx: m.trainIdx for row in reverse if len(row) == 2 and row[0].distance < .72*row[1].distance for m in [row[0]]}
        pairs = [(i,j) for i,j in fwd.items() if rev.get(j) == i]
        if len(pairs) < 7:
            return None
        src = np.float32([kp_a[i].pt for i,_ in pairs]) + [x,y]
        dst = np.float32([kp_b[j].pt for _,j in pairs]) + [x0,y0]
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.8, maxIters=500, confidence=.995)
        if matrix is None or inliers is None:
            return None
        support = src[inliers.ravel()!=0]
        if len(support) < max(6, len(pairs)*.62) or np.any(np.ptp(support, axis=0) < [w*.22,h*.22]):
            return None
        linear = matrix[:,:2]; sv = np.linalg.svd(linear, compute_uv=False)
        if np.linalg.det(linear) <= 0 or sv[-1] < .62 or sv[0] > 1.65 or sv[0]/sv[-1] > 1.8:
            return None
        out = _map_shape(shape, prev.shape[1], prev.shape[0], matrix, align_tol=.006)
        if out is None:
            return None
        # Require the transformed ROI to retain a measurable amount of local edge energy.
        old_roi = cv2.Canny(old[y:y+h, x:x+w], 40, 120)
        bx, by, br, bb = cv2.boundingRect(np.asarray(mask_for(out, prev.shape[0], prev.shape[1]), np.uint8))
        new_roi = cv2.Canny(new[by:bb, bx:br], 40, 120) if br > bx and bb > by else None
        if new_roi is None or np.count_nonzero(new_roi) < max(8, .18*np.count_nonzero(old_roi)):
            return None
        return out
    except (cv2.error, ValueError, TypeError, IndexError):
        return None
def track_shape(prev, next, shape):
    """Track one frame using verified optical flow, then try template recovery."""
    if shape is None or prev is None or next is None or prev.shape != next.shape:
        return None
    a, mask, x, y, w, h = _gray_roi(prev,shape)
    from lab.partial_track import ambiguous_match, visible_patch
    bounds=(x,y,w,h)
    b=next if next.ndim==2 else cv2.cvtColor(next,cv2.COLOR_BGR2GRAY)
    if min(w,h)>=12:
        if ambiguous_match(a,b,mask,bounds): return None
        guess=_flow_candidate(a,b,mask,bounds,shape)
        if guess is not None: return guess
    guess=_template_track(prev,next,shape)
    if guess is not None: return guess
    guess = _orb_track(prev, next, shape)
    if guess is not None: return guess
    return visible_patch(a,b,mask,bounds)

"""Conservative local-texture recovery when a full annotation cannot be tracked."""
from __future__ import annotations

import cv2
import numpy as np


def _peaks(image, tile, x, y, radius):
    k = tile.shape[0]
    l, t = max(0, x-radius), max(0, y-radius)
    search = image[t:min(image.shape[0], y+k+radius), l:min(image.shape[1], x+k+radius)]
    if min(search.shape) < k:
        return 0., 0., x, y
    scores = cv2.matchTemplate(search, tile, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv2.minMaxLoc(scores)
    scores[max(v-2,0):v+3, max(u-2,0):u+3] = -1
    return peak, float(scores.max()), l+u, t+v


def _grid(mask, bounds, ns):
    x, y, w, h = bounds
    k = min(21, max(7, (min(w,h)//5)|1))
    if min(w,h) < k:
        return
    xs = np.unique(np.linspace(x, x+w-k, ns).round().astype(int))
    ys = np.unique(np.linspace(y, y+h-k, ns).round().astype(int))
    for row, t in enumerate(ys):
        for col, l in enumerate(xs):
            if np.all(mask[t:t+k,l:l+k]):
                yield row, col, l, t, k


def ambiguous_match(a, b, mask, bounds):
    """Veto an otherwise strong flow result if patches have duplicate exact peaks."""
    duplicates = unique = 0
    radius = min(96, max(22, max(bounds[2:])//2))
    for _,_,x,y,k in _grid(mask,bounds,4):
        tile = a[y:y+k,x:x+k]
        if tile.std() < 7:
            continue
        first,second,_,_ = _peaks(b,tile,x,y,radius)
        if first >= .92:
            if second >= first-.025:
                duplicates += 1
            else:
                unique += 1
    return duplicates >= 3 and duplicates >= 4*max(1,unique)


def visible_patch(a,b,mask,bounds):
    """Return a rectangle supported by mutually unique, agreeing translated patches.

    Use tiny overlapping patches in the previous mask. Fit translation only; the
    normal flow path already handles broadly supported rotation, scale and shear.
    Never use the hull of disjoint votes: that could bridge across an occluder.
    """
    x,y,w,h = bounds
    if min(w,h)<12 or max(w,h)>2048:
        return None
    radius = min(80, max(18, round(max(w,h)*.65)))
    matches = []
    for row,col,l,t,k in _grid(mask,bounds,9):
        tile = a[t:t+k,l:l+k]
        if tile.std() < 7:
            continue
        best,second,u,v = _peaks(b,tile,l,t,radius)
        if best < .84 or best-second < .085:
            continue
        back,runner,ox,oy = _peaks(a,b[v:v+k,u:u+k],u,v,radius)
        if back < .84 or back-runner < .085 or max(abs(ox-l),abs(oy-t))>1:
            continue
        matches.append((u-l,v-t,l,t,k))
    if len(matches)<4:
        return None
    points = np.array(matches, dtype=int)
    delta = points[:,:2]
    agrees = np.max(np.abs(delta[:,None]-delta),axis=2) <= 2
    group = agrees[np.argmax(agrees.sum(axis=1))]
    if group.sum()<max(4,len(points)*.72):
        return None
    votes = points[group]
    k = votes[0,4]
    if min(np.ptp(votes[:,2:4], axis=0)) < max(3,k//2):
        return None
    dx,dy = np.rint(np.median(votes[:,:2],axis=0)).astype(int)
    # Verify every proposed pixel by inclusion in at least one good patch.
    # Bounded ROI-local support (one mask, no whole-image score volumes).
    support = np.zeros((h,w),np.uint8)
    for _,_,l,t,k in votes:
        support[t-y:t-y+k,l-x:l-x+k]=255
    # Use a contiguous fully supported rectangle, not a component bounding box.
    # Coarse cells are accepted only if *every* pixel in that cell was supported.
    rows = np.unique(np.linspace(0,h,min(33,h+1)).round().astype(int))
    cols = np.unique(np.linspace(0,w,min(33,w+1)).round().astype(int))
    sums = cv2.integral((support!=0).astype(np.uint8))[np.ix_(rows,cols)]
    cell = np.diff(np.diff(sums,axis=0),axis=1) == np.outer(np.diff(rows),np.diff(cols))
    best_area = 0; box = None
    for top in range(len(rows)-1):
        valid = np.ones(len(cols)-1,bool)
        for bot in range(top,len(rows)-1):
            valid &= cell[bot]
            if not valid.any(): break
            cuts = np.flatnonzero(np.diff(np.r_[False,valid,False]))
            for left,right in cuts.reshape(-1,2):
                rw,rh = cols[right]-cols[left],rows[bot+1]-rows[top]
                if min(rw,rh)<max(8,k//2) or rw*rh<=best_area: continue
                best_area=rw*rh
                box=[int(x+cols[left]+dx),int(y+rows[top]+dy),int(x+cols[right]-1+dx),int(y+rows[bot+1]-1+dy)]
    if box is None or best_area < max(90,.065*cv2.countNonZero(mask[y:y+h,x:x+w])):
        return None
    l,t,r,d=box
    if l<0 or t<0 or r>=b.shape[1] or d>=b.shape[0]: return None
    return {'kind':'rect','points':[[l,t],[r,d]]}

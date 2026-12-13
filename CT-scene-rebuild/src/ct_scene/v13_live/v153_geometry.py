"""Invert the swept road surface rather than snapping to the nearest segment."""
import numpy as np


def _cross(a, b):
    return a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]


def invert_strip(points, station, centers, normals, origin, xp=np):
    """Refine a one-metre station grid using the forward map's interpolated normal.

    The centreline projection is just the initial estimate. Reject folded cells,
    large jumps and points outside the strip instead of extending the last row.
    Works on NumPy or an explicitly supplied torch backend.
    """
    start = station-origin
    u = start

    def evaluate(u):
        i = u.clip(0, len(centers)-2)
        i = i.astype(np.int64) if xp is np else i.long()
        t = (u-i)[:, None]
        v = centers[i+1]-centers[i]
        dn = normals[i+1]-normals[i]
        n = normals[i]+dn*t
        r = points-centers[i]-v*t
        return r, n, _cross(v,n)-_cross(r,dn)

    for _ in range(3):
        r,n,det = evaluate(u)
        u = (u+(_cross(r,n)/det.clip(.25, 4.)).clip(-.5,.5)).clip(0,len(centers)-1)
    r,n,det = evaluate(u)
    norm = (n*n).sum(1).clip(1e-10, None)**.5
    n = n/norm[:,None]
    error = abs(_cross(r,n))
    valid = (det > .25) & (abs(u-start) <= 1.) & (error <= .003)
    return u+origin, (r*n).sum(1), valid


def rectify_grid(points, station, offset, centers, normals, origin, half_width):
    """Limit temporary tensors to one tile and leave ambiguous branches unchanged."""
    import torch
    for p,s,d in zip(points.split(131072),station.split(131072),offset.split(131072)):
        new_s,new_d,valid = invert_strip(p,s,centers,normals,origin,torch)
        valid &= (d.abs() <= half_width) & ((new_d-d).abs() <= .15)
        s.copy_(torch.where(valid,new_s,s))
        d.copy_(torch.where(valid,new_d,d))


def sample_extent(lower, step, count):
    """align_corners=True maps to the last sampled centre, not the requested end."""
    if count < 2 or step <= 0:
        raise ValueError("Invalid road texture extent")
    return float(lower+step*(count-1))


def _rotation(angles):
    import cv2
    return cv2.Rodrigues(np.array([angles[0],0.,angles[1]], dtype=float))[0]


def fit_plane(image, mask, camera_points, intrinsic, target):
    """Estimate residual local slope and bank, validating on disjoint spatial blocks."""
    import cv2
    h,w = mask.shape
    def project(delta):
        uv = camera_points @ _rotation(delta).T @ intrinsic.T
        return (uv[:,:2]/uv[:,2:]).astype(np.float32)

    def sample(field, uv):
        return cv2.remap(field, uv.reshape(-1,1,2), None, cv2.INTER_LINEAR).reshape(-1)

    uv = project([0.,0.])
    if not len(uv):
        return np.zeros(2)
    keep = (sample(cv2.erode(mask.astype(np.uint8),np.ones((15,15),np.uint8)),uv) > 0)
    keep &= (uv[:,0]>8)&(uv[:,1]>8)&(uv[:,0]<w-9)&(uv[:,1]<h-9)
    if keep.sum()<150:
        return np.zeros(2)
    camera_points,uv,target = camera_points[keep],uv[keep],target[keep]
    gray = cv2.GaussianBlur(image,(5,5),1.)
    train = ((uv[:,0]//48+uv[:,1]//48)%2)==0
    if min(train.sum(),(~train).sum()) < 60:
        return np.zeros(2)
    base = sample(gray,uv)
    residual = base-target
    residual -= np.median(residual)
    eps = .0008
    jac = np.column_stack([(sample(gray,project(step))-sample(gray,project(-step)))/(2*eps)
                            for step in np.eye(2)*eps])
    weights = train/(1.+(residual/.065)**2)
    design = jac.T * weights
    gram = design @ jac
    if np.linalg.eigvalsh(gram)[0] < 2.*train.sum():
        return np.zeros(2)
    delta = -np.linalg.solve(gram + np.eye(2)*train.sum(),design @ residual)
    delta = np.clip(delta, -np.radians([.12,.25]), np.radians([.12,.25]))
    trial = sample(gray,project(delta))-target
    trial -= np.median(trial)
    loss = lambda x: np.minimum(np.abs(x),.12)
    for region in (train,~train):
        if loss(trial[region]).mean() >= .992*loss(residual[region]).mean():
            return np.zeros(2)
    return delta


def calibrate_road(views, xy, reference, weight, step, start):
    """Use training images only. Apply the correction only to road texture projections."""
    import cv2
    applied = []
    stride = max(1,round(.18/step))
    grid = xy.reshape(*weight.shape,2)
    ref = cv2.cvtColor(reference,cv2.COLOR_RGB2GRAY)
    for v in views:
        if v["camera_id"]!="front" or v["is_val"]:
            continue
        first = max(0,int((v["ego_s"]+4.-start)/step))
        sl = np.s_[first:first+int(22/step):stride,::stride]
        ok = weight[sl] > .10
        vm = v["viewmat_np"]
        pc = grid[sl][ok] @ vm[:3,:2].T + vm[:3,3]
        use = (pc[:,2] > 6.) & (pc[:,2] < 22.)
        if use.sum()<150:
            continue
        delta = fit_plane(cv2.cvtColor(v["img_exp_f32"],cv2.COLOR_RGB2GRAY),
                          v.get("sem_road_f32",v["bev_mask_f32"]),pc[use],v["K_np"],ref[sl][ok][use])
        if np.any(delta):
            corrected = vm.copy()
            corrected[:3] = _rotation(delta) @ vm[:3]
            v["road_view"] = corrected
            applied.append(np.degrees(delta).tolist())
    return dict(adjusted=len(applied), max_abs_deg=np.abs(applied or [[0.,0.]]).max(axis=0).tolist())

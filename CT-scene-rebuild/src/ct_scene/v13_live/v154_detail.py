"""Fine luminance from native front observations in the shared PCA road frame."""
import cv2
import numpy as np


def tile_projection(view, center, rotation, bounds, shape):
    """Return a clipped atlas tile and the tile-pixel to undistorted image homography."""
    h,w = shape
    u0,u1,v0,v1 = bounds
    step = np.array([(u1-u0)/(w-1),(v1-v0)/(h-1)])
    origin = np.array([u0,v0])
    vm = view.get("road_view",view["viewmat_np"])
    # Optical x and z are an invertible local horizontal parametrization.
    basis = vm[[0,2],:2].astype(float)
    if abs(np.linalg.det(basis)) < .5:
        return None
    corners = np.array([[-9,3],[9,3],[9,17],[-9,17]])
    world = (corners-vm[[0,2],3]) @ np.linalg.inv(basis).T
    pix = ((world-center) @ rotation.T-origin)/step
    left,top = np.maximum(np.floor(pix.min(0)).astype(int),0)
    right,bottom = np.minimum(np.ceil(pix.max(0)).astype(int)+1,[w,h])
    if left>=right or top>=bottom:
        return None
    offset = center+(origin+step*[left,top]) @ rotation
    matrix = np.column_stack((vm[:3,:2] @ rotation.T * step,
                              vm[:3,:2] @ offset+vm[:3,3]))
    return np.s_[top:bottom,left:right],view["K_np"] @ matrix


def resolve_luma(weight, weighted, square, count, base, visible):
    """Prefer consistent evidence; reject isolated samples and foreground conflicts."""
    denom = np.maximum(weight,1e-7)
    mean = weighted/denom
    var = np.maximum(0.,square/denom-mean**2)
    agree = np.clip(1.-var/.008,0.,1.)
    delta = mean-base
    agreement = np.clip((.19-np.abs(delta))/.10,0.,1.)
    valid = (count>=2) & visible & (weight>.08)
    gain = valid*np.minimum(weight,1.)*agree*agreement
    # Keep broad illumination from the base; only transfer supported local detail.
    smooth = cv2.GaussianBlur(gain*delta,(11,11),2.2)
    mass = cv2.GaussianBlur(gain,(11,11),2.2)
    high = delta-smooth/np.maximum(mass,.01)
    correction = np.clip(.85*high+.12*delta,np.minimum(0.,delta),np.maximum(0.,delta))
    return gain*correction, valid


def build_detail(views, center, rotation, bounds, base_rgba, resolution):
    """At most one bounded atlas. Accumulate in strips to cap host memory."""
    u0,u1,v0,v1 = bounds
    w,h = np.ceil(np.array([u1-u0,v1-v0])/.02).astype(int)+1
    if resolution<=.020001 or w*h>85_000_000:
        return None,dict(active=False, reason="native_resolution_or_atlas_budget")
    gray = cv2.cvtColor(base_rgba[:,:,:3],cv2.COLOR_RGB2GRAY)
    alpha = base_rgba[:,:,3]
    sx,sy = (gray.shape[1]-1)/(w-1),(gray.shape[0]-1)/(h-1)
    atlas = np.zeros((h,w),np.float16)
    layers = []
    for v in views:
        if v["camera_id"]!="front" or v["is_val"]:
            continue
        tile = tile_projection(v,center,rotation,bounds,(h,w))
        if tile is None:
            continue
        support = v["road_clear_np"] & ~v.get("gs_exclude_np",np.zeros((),bool))
        if not support.any():
            continue
        y = cv2.cvtColor(v["img_exp_f32"],cv2.COLOR_RGB2GRAY)
        feather = cv2.distanceTransform(support.astype(np.uint8),cv2.DIST_L2,3)
        mask = np.clip((feather-2.)/14.,0.,1.)*np.clip(np.minimum(y,1.-y)/.09,.05,1.)
        layers.append((*tile,cv2.merge([y,mask]),v["K_np"][0,0],v["K_np"][0,2]))
    if len(layers)<2:
        return None,dict(active=False,reason="insufficient_front_support")
    area = 0
    for x in range(0,w,768):
        a,b = max(0,x-6),min(w,x+774)
        shape = (h,b-a)
        weight,weighted,square,count = np.zeros((4,*shape),np.float32)
        for (rows,cols),proj,source,fx,cx in layers:
            lo,hi = max(cols.start,a),min(cols.stop,b)
            if lo>=hi:
                continue
            matrix = proj.copy()
            matrix[:,2] += proj[:,0]*(lo-cols.start)
            yy,xx = np.ogrid[:rows.stop-rows.start,:hi-lo]
            depth = (matrix[2,0]*xx+matrix[2,1]*yy+matrix[2,2]).astype(np.float32)
            lateral = (matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2]-cx*depth)/fx
            data = cv2.warpPerspective(source,matrix,(hi-lo,len(yy)),
                                       flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            color = data[:,:,0]
            q = data[:,:,1]*np.exp(-.5*((depth-8.)/3.)**2)
            q *= np.clip((depth-4.)/2.,0.,1.)*np.clip((16.-depth)/4.,0.,1.)
            q *= np.clip((8.-np.abs(lateral))/3.,0.,1.)
            sl = rows,slice(lo-a,hi-a)
            weight[sl] += q
            weighted[sl] += q*color
            square[sl] += q*color*color
            count[sl] += q>.04
        matrix = np.array([[sx,0.,a*sx],[0.,sy,0.]])
        def resample(field):
            return cv2.warpAffine(field,matrix,(b-a,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        corr,valid = resolve_luma(weight,weighted,square,count,resample(gray),resample(alpha)>.95)
        end = min(w,x+768)
        atlas[:,x:end] = corr[:,x-a:end-a]
        area += int(valid[:,x-a:end-a].sum())
    if not area:
        return None,dict(active=False,reason="no_repeated_support")
    return atlas,dict(active=True,step_m=[float((u1-u0)/(w-1)),float((v1-v0)/(h-1))],
                      supported_m2=round(area*(u1-u0)*(v1-v0)/((w-1)*(h-1)),3),
                      source_views=len(layers))

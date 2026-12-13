"""Observation selection and matched, held-out road diagnostics."""
import cv2
import numpy as np


def near_blend(positions):
    """Adapt front fusion to the distance between successive observations."""
    if len(positions) < 2:
        return 0.
    step = np.median(np.abs(np.diff(positions)))
    return float(np.clip((step - 1.) / 2.5, 0., 1.))


def mask_feather(mask):
    """Smoothly fade unreliable samples at the image and road-mask edges."""
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    t = np.clip(distance / max(1., mask.shape[0] * .10), 0., 1.)
    return t * t * (3. - 2. * t)


def source_quality(rgb, mask):
    """Measure edge acuity after denoising, excluding mask boundaries."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(y, (5,5), .85)
    detail = np.abs(blur-cv2.GaussianBlur(blur, (9,9), 2.))
    contrast = cv2.blur(detail, (7,7))
    acuity = np.clip((contrast-.004)/.045, 0., 1.)
    exposure = np.clip(np.minimum(y, 1.-y)/.14, 0., 1.)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((7,7),np.uint8))
    return (.55 + interior*exposure*(.45+1.6*acuity)).astype(np.float32)


def selective_detail(base, candidate, repeated, observed):
    """Transfer local detail without moving texels or changing support."""
    valid = cv2.erode((observed & repeated).astype(np.uint8), np.ones((5,5),np.uint8))
    delta = candidate-base
    high = delta-cv2.GaussianBlur(delta, (7,7), 1.3)
    difference = np.max(np.abs(delta),axis=2)
    strength = valid*np.clip((.18-difference)/.09,0,1)
    # No extrapolation beyond the two measured reconstructions.
    adjust = np.clip(.45*high+.45*delta,np.minimum(delta,0.),np.maximum(delta,0.))
    return base + strength[...,None]*adjust


def enhance_ground(rgb, enhanced, packet):
    if packet is None:
        return rgb
    visible = ((packet["support"] >= 245) & (packet["ground_depth"] > 0)
               & (packet["rgba"][...,3] < 20))
    interior = cv2.erode(visible.astype(np.uint8), np.ones((5,5),np.uint8))
    y = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    edge = np.abs(y-cv2.GaussianBlur(y,(7,7),1.5))
    amount = interior*np.clip(edge/5.,0.,1.)*np.clip(np.minimum(y,255-y)/32.,0.,1.)
    diff = np.clip(enhanced.astype(np.float32)-rgb,-8.,8.)
    return np.rint(rgb+amount[...,None]*diff).clip(0,255).astype(np.uint8)


def road_metrics(reference, image, mask):
    """Same pixel mask for both renders. Unsupported strong edges are a proxy."""
    a,b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (reference,image)]
    def low(x):
        return cv2.GaussianBlur(x,(11,11),1.5)
    x,y = low(a),low(b)
    ssim = ((2*x*y+.01**2)*(2*(low(a*b)-x*y)+.03**2) /
            ((x*x+y*y+.01**2)*(low(a*a)+low(b*b)-x*x-y*y+.03**2)))
    def gradient(z):
        return cv2.magnitude(cv2.Sobel(z,-1,1,0),cv2.Sobel(z,-1,0,1))*.25
    ga,gb = gradient(a),gradient(b)
    edges = (ga > .12) & mask
    strong = (gb > .12) & mask
    near = cv2.dilate(edges.astype(np.uint8),np.ones((5,5),np.uint8))
    return dict(pixels=int(mask.sum()), ssim=float(ssim[mask].mean()),
                edge_count=int(edges.sum()), gradient_sum=float(gb[edges].sum()),
                strong=int(strong.sum()), unmatched=int((strong & (near==0)).sum()),
                mae=float(np.abs(a-b)[mask].mean()))


def aggregate(items):
    sums = {key:sum(r[key] for r in items) for key in items[0]}
    return dict(pixels=sums["pixels"], views=len(items),
                ssim=sum(r["ssim"]*r["pixels"] for r in items)/sums["pixels"],
                mae=sum(r["mae"]*r["pixels"] for r in items)/sums["pixels"],
                sharpness=sums["gradient_sum"]/max(1,sums["edge_count"]),
                unmatched_edge_ratio=sums["unmatched"]/max(1,sums["strong"]))

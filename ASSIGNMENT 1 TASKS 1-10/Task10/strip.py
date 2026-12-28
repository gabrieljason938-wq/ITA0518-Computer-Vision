"""Shared synthetic strip generator and golden-template inspector (Tasks 5-10).
FOV 120 x 90 mm; strip 90 mm across the belt (x), 60 mm along it (y)."""
import cv2, numpy as np
SS = 40.0                                   # supersampling, px per mm
CENTRES = [(27 + c*16.5, 31 + r*28) for r in range(2) for c in range(5)]   # mm

def scene(kind="ok", seed=0, jitter=True, ss=SS):
    """Ideal grey-level scene (float, 8-bit units). kind: ok missing chip crack pinhole."""
    g = np.random.default_rng(seed)
    px = lambda *v: tuple(int(round(a*ss)) for a in v)
    img = np.full((int(90*ss), int(120*ss)), 45, np.float32)
    dx, dy = g.uniform(-1, 1, 2) if jitter else (0, 0)
    cv2.rectangle(img, px(15+dx, 15+dy), px(105+dx, 75+dy), 150, -1)
    ink = np.zeros(img.shape, np.uint8)
    cv2.putText(ink, "SafeCure 500mg  B.No 2611", px(22+dx, 46+dy), 0, ss/9, 255, max(1, int(ss/4)))
    img[ink > 0] = 80
    bad = int(g.integers(10))
    for i, (cx, cy) in enumerate(CENTRES):
        x, y = cx+dx, cy+dy
        cv2.circle(img, px(x, y), int(5*ss), 112, -1, cv2.LINE_AA)
        if i == bad and kind == "missing": continue
        cv2.circle(img, px(x, y), int(4*ss), 225, -1, cv2.LINE_AA)
        if i == bad and kind == "chip":                       # 0.4-0.9 mm deep bite at the rim
            a, depth = g.uniform(0, 2*np.pi), g.uniform(0.4, 0.9)
            d = 4 + 1.0 - depth
            cv2.circle(img, px(x+d*np.cos(a), y+d*np.sin(a)), int(1.0*ss), 112, -1, cv2.LINE_AA)
        if i == bad and kind == "crack":                      # 0.25 mm wide, 8-12 levels darker
            a = g.uniform(0, np.pi); u = 3.2*np.array([np.cos(a), np.sin(a)])
            cv2.line(img, px(x-u[0], y-u[1]), px(x+u[0], y+u[1]), float(225-g.uniform(8, 12)), int(0.25*ss))
    if kind == "pinhole":
        cv2.circle(img, px(g.uniform(30, 90)+dx, g.uniform(68, 72)+dy), int(g.uniform(.2, .35)*ss), 40, -1)
    return img

def capture(img, mmpp, blur_mm=0.0, noise=1.5, gain=1.0, ambient=False, bits=8, seed=0,
            interp=cv2.INTER_AREA, ss=SS):
    """Motion blur along the belt, sampling, lighting, noise and quantisation."""
    g = np.random.default_rng(seed+999)
    if blur_mm*ss > 1:
        img = cv2.blur(img, (1, int(round(blur_mm*ss))))
    size = (int(round(120/mmpp)), int(round(img.shape[0]/ss/mmpp)))
    out = cv2.resize(img, size, interpolation=interp)
    if ambient:                                               # uneven hall light + glare patches
        h, w = out.shape
        out = out*np.linspace(0.75, 1.15, w, dtype=np.float32)
        gl = np.zeros_like(out)
        for _ in range(3):
            cv2.circle(gl, (int(g.integers(w//5, 4*w//5)), int(g.integers(h//4, 3*h//4))), int(2.5/mmpp), 80, -1)
        out = out + cv2.GaussianBlur(gl, (0, 0), 1.0/mmpp)
    out = out*gain + g.normal(0, noise, out.shape)
    top = 4095 if bits == 12 else 255
    return np.clip(out*(top/255)+0.5, 0, top).astype(np.uint16 if bits == 12 else np.uint8)

def align(img, gold):
    """Shift img so that the strip centroid matches the golden image."""
    def centre(a):
        m = cv2.moments((a > 80).astype(np.uint8), True); return m["m10"]/m["m00"], m["m01"]/m["m00"]
    (x, y), (gx, gy) = centre(img), centre(gold)
    M = np.float32([[1, 0, gx-x], [0, 1, gy-y]])
    return cv2.warpAffine(img, M, img.shape[::-1], borderMode=cv2.BORDER_REPLICATE)

def inspect(img, gold, mmpp, crack_thr=5.0):
    """True = reject. img and gold are in 8-bit units (uint8 or float)."""
    a = align(img.astype(np.float32), gold.astype(np.float32))
    a *= np.median(gold[gold > 80]) / max(np.median(a[a > 80]), 1)      # brightness normalise
    s = max(0.5, 0.07/mmpp)
    d = cv2.GaussianBlur(gold.astype(np.float32), (0, 0), s) - cv2.GaussianBlur(a, (0, 0), s)
    tabs = np.zeros(d.shape, np.uint8); foil = np.zeros(d.shape, np.uint8)
    p = lambda v: int(round(v/mmpp))
    cv2.rectangle(foil, (p(17), p(17)), (p(103), p(73)), 1, -1)
    for x, y in CENTRES:
        cv2.circle(tabs, (p(x), p(y)), p(3.85), 1, -1)
        cv2.circle(foil, (p(x), p(y)), p(5.6), 0, -1)
    def biggest(mask):
        n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        return 0 if n < 2 else st[1:, 4].max()*mmpp**2
    return bool(biggest((d > 35) & (tabs > 0)) > 0.06 or biggest((d > crack_thr) & (tabs > 0)) > 0.5
                or biggest((d > 45) & (foil > 0)) > 0.08)

KINDS = ["ok", "missing", "chip", "crack", "pinhole"]
def dataset(n=100):
    """n scenes, 40 good and 60 defective; same seeds for every configuration."""
    for i in range(n):
        k = ["ok", "missing", "ok", "chip", "crack"][i % 5] if i % 10 != 9 else "pinhole"
        yield i, k, scene(k, 100+i)

def golden(mmpp, **kw):
    return capture(scene("ok", 0, jitter=False), mmpp, noise=0, **kw)

def score(res):
    """res: list of (kind, rejected)."""
    bad = [r for k, r in res if k != "ok"]; good = [r for k, r in res if k == "ok"]
    out = dict(acc=round(100*(sum(bad)+len(good)-sum(good))/len(res), 1), escapes=len(bad)-sum(bad),
               defective=len(bad), false_rej=sum(good), good=len(good))
    for t in KINDS[1:]:
        v = [r for k, r in res if k == t]
        if v: out[t] = f"{sum(v)}/{len(v)}"
    return out

"""Task 10: 0.1 mm pin-holes and back-lit coating cracks; strategies A, B, C."""
import json, os, time, cv2, numpy as np
os.makedirs("out", exist_ok=True); S = 100; R = {}   # 100 px/mm scene, 12 x 12 mm foil patch

def patch(hole, seed, transmit=False, daylight=1.0):
    g = np.random.default_rng(seed)
    img = np.full((1200, 1200), 4 if transmit else 150, np.float32)
    for _ in range(4):                                  # dust: dark in reflection, not seen in transmission
        c = tuple(int(v) for v in g.integers(150, 1050, 2))
        if not transmit: cv2.circle(img, c, int(g.uniform(.04, .1)*S), 80, -1)
    if hole:
        c = tuple(int(v) for v in g.integers(150, 1050, 2))
        cv2.circle(img, c, int(0.05*S), 230 if transmit else 70, -1, cv2.LINE_AA)
    return img*(1 if transmit else daylight)

def sample(img, mmpp, blur_mm, seed, noise=1.5):
    if blur_mm*S > 1: img = cv2.blur(img, (1, int(round(blur_mm*S))))
    n = int(round(12/mmpp))
    out = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
    return np.clip(out+np.random.default_rng(seed).normal(0, noise, out.shape), 0, 255).astype(np.uint8)

def find(img, transmit):
    if transmit: return bool((img > 30).sum() > 0)
    return bool(((np.median(img)-img.astype(float)) > 25).sum() > 0)

for name, mmpp, exp_ms, tr in [("old 2MP", 0.075, 0.1, False), ("A ROI 2MP", 0.075, 0.05, False),
                               ("B 0.033 reflect", 1/30, 0.02, False), ("C back-light 0.04", 0.04, 0.025, True)]:
    blur = 800*exp_ms/1000
    hit = sum(find(sample(patch(True, i, tr), mmpp, blur, i), tr) for i in range(30))
    fa = sum(find(sample(patch(False, 100+i, tr), mmpp, blur, i), tr) for i in range(30))
    R[name] = dict(mmpp=round(mmpp, 3), blur_mm=round(blur, 3), px_per_hole=round(0.1/mmpp, 1), detected=hit, false_alarm=fa)
    cv2.imwrite(f"out/t10_{name[0]}{'_old' if name.startswith('old') else ''}.png",
                cv2.resize(sample(patch(True, 2, tr), mmpp, blur, 2), (400, 400), interpolation=cv2.INTER_NEAREST))

def tablet(crack, seed, back):
    """8 mm tablet before sealing. Back-light leaks through a crack; in top light it is invisible."""
    g = np.random.default_rng(seed); img = np.full((300, 300), 2 if back else 45, np.float32)
    cv2.circle(img, (150, 150), 120, 25 if back else 225, -1)
    if crack:
        a = g.uniform(0, np.pi); u = (80*np.cos(a), 80*np.sin(a))
        cv2.line(img, (int(150-u[0]), int(150-u[1])), (int(150+u[0]), int(150+u[1])), 90 if back else 225, 4)
    return np.clip(img+g.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)

def find_crack(img, back):
    core = np.zeros(img.shape, np.uint8); cv2.circle(core, (150, 150), 108, 1, -1)
    v = cv2.GaussianBlur(img, (3, 3), 0).astype(float); d = v-np.median(v[core > 0]) if back else np.median(v[core > 0])-v
    return bool(((d > 20) & (core > 0)).sum() > 100)

for back in (False, True):
    R[f"crack_{'back' if back else 'top'}"] = dict(detected=sum(find_crack(tablet(True, i, back), back) for i in range(30)),
        false_alarm=sum(find_crack(tablet(False, 50+i, back), back) for i in range(30)))
cv2.imwrite("out/t10_crack_top.png", tablet(True, 1, False)); cv2.imwrite("out/t10_crack_back.png", tablet(True, 1, True))
# processing time for a whole strip area (90 x 60 mm) at each sampling
for name, mmpp in [("old", 0.075), ("B", 1/30), ("C", 0.04)]:
    im = np.full((int(60/mmpp), int(90/mmpp)), 150, np.uint8); t = time.perf_counter()
    for _ in range(5):
        d = cv2.GaussianBlur(im, (5, 5), 0); cv2.connectedComponentsWithStats((d < 125).astype(np.uint8))
    R[f"ms_{name}"] = round((time.perf_counter()-t)*200, 1); R[f"MB_{name}"] = round(im.size/1e6, 2)
print(R); json.dump(R, open("out/t10.json", "w"))

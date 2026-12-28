"""Synthetic blister-strip images. 8 px = 1 mm, so the 120 x 90 mm view is 960 x 720 px."""
import cv2, numpy as np

PPM = 8
CENTRES = [(int((27 + c*16.5)*PPM), int((31 + r*28)*PPM)) for r in range(2) for c in range(5)]
COLOURS = {"white": (228,230,232), "yellow": (60,205,235), "pink": (170,140,235)}   # BGR

def make_strip(seed, defect="ok", colour=None, light=1.0, glare=True):
    """defect: ok / missing / broken / wrong_colour / spot (spot = foreign black mark).
    Returns the image and the true label of each of the 10 tablets."""
    rng = np.random.default_rng(seed)
    colour = colour or list(COLOURS)[seed % 3]
    img = np.full((720,960,3), 45, np.float32)                       # belt
    img[120:600, 120:840] = 150                                      # foil strip 90 x 60 mm
    img[120:600, 120:840] += rng.normal(0,6,(480,720,1))
    ink = np.zeros((720,960), np.uint8)                              # printed text
    cv2.putText(ink, "SafeCure 500mg  B.No 2611", (170,370), 0, 0.9, 255, 2)
    img[ink > 0] = 70
    labels = ["ok"]*10
    bad = int(rng.integers(10))
    if defect != "ok": labels[bad] = defect
    dx, dy = rng.integers(-8,9,2)                                    # +/- 1 mm position error
    for i,(x,y) in enumerate(CENTRES):
        x, y = int(x+dx), int(y+dy)
        cv2.circle(img, (x,y), 40, (112,112,112), -1, cv2.LINE_AA)   # cavity
        if labels[i] == "missing": continue
        col = COLOURS[colour]
        if labels[i] == "wrong_colour":
            col = COLOURS[[c for c in COLOURS if c != colour][int(rng.integers(2))]]
        cv2.circle(img, (x,y), 32, col, -1, cv2.LINE_AA)             # 8 mm tablet
        if labels[i] == "broken":
            a = rng.uniform(0, 2*np.pi)
            cv2.circle(img, (int(x+34*np.cos(a)), int(y+34*np.sin(a))), int(rng.integers(16,30)), (112,112,112), -1, cv2.LINE_AA)
        if labels[i] == "spot": cv2.circle(img, (x+8,y-6), 6, (30,30,30), -1)
    if glare:                                                        # specular patches
        g = np.zeros((720,960), np.float32)
        for _ in range(3):
            cv2.circle(g, (int(rng.integers(150,810)), int(rng.integers(150,570))), int(rng.integers(12,35)), 110, -1)
        img += cv2.GaussianBlur(g, (0,0), 9)[...,None]
    img = img*light + rng.normal(0,2,img.shape)
    return np.clip(img,0,255).astype(np.uint8), labels

def strip_label(labels):
    return next((l for l in labels if l != "ok"), "ok")

def test_set(n=60, start=1000, spots=False):
    kinds = ["ok","missing","broken","wrong_colour"]
    for i in range(n):
        light = [1.0, 1.0, 0.7, 1.2][(i//4) % 4]
        d = "spot" if spots else kinds[i % 4]
        img, lab = make_strip(start+i, d, light=light)
        yield f"strip_{i:03d}", img, lab, d, light

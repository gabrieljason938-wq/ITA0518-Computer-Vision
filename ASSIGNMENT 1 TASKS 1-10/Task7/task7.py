"""Task 7: 12, 8, 6, 5 and 4 bit images."""
import json, os, cv2, numpy as np
from strip import *
os.makedirs("out", exist_ok=True); PIX = 0.075; R = {}

def requantise(img, bits):
    step = 2**(8-bits); return (img//step*step + step//2).astype(np.uint8) if bits < 8 else img

gold = golden(PIX)
# crack contrast is measured on a crack of exactly known position
ok = scene("ok", 100+4); cr = scene("crack", 100+4)
mask = cv2.resize(((ok-cr) > 5).astype(np.float32), (1600, 1200), interpolation=cv2.INTER_AREA) > 0.7
ring = (cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
for bits in (12, 8, 6, 5, 4):
    res = []; sizes = []; con = []
    for i, k, s in dataset():
        if bits == 12:
            raw = capture(s, PIX, bits=12, seed=i); img = raw.astype(np.float32)*255/4095
        else:
            raw = img = requantise(capture(s, PIX, seed=i), bits)
        res.append((k, inspect(img, gold, PIX)))
        if i < 10: sizes.append(len(cv2.imencode(".png", raw)[1]))
    c = capture(cr, PIX, bits=12 if bits == 12 else 8, seed=4).astype(np.float32)
    c = c*255/4095 if bits == 12 else requantise(c.astype(np.uint8), bits).astype(np.float32)
    ramp = np.tile(np.linspace(200, 230, 400, dtype=np.float32), (60, 1))     # smooth coating shading
    q = ramp if bits >= 8 else requantise(ramp.astype(np.uint8), bits)
    a = np.uint8(np.clip(ramp, 0, 255)); b = np.uint8(q)
    lab = lambda g: cv2.cvtColor(cv2.merge([g, g, g]), cv2.COLOR_BGR2LAB).astype(float)[..., 0]*100/255
    mb = float(np.mean(sizes))/1e6
    R[bits] = dict(score(res), contrast=round(float(c[ring].mean()-c[mask].mean()), 1),
                   ramp_levels=int(len(np.unique(b if bits < 8 else a))), deltaE=round(float(np.abs(lab(a)-lab(b)).mean()), 2),
                   png_MB=round(mb, 3), day_GB=round(mb*115200/1e3, 1), month_TB=round(mb*3.456e6/1e6, 2))
    print(bits, R[bits])
    view = requantise(capture(cr, PIX, seed=4), min(bits, 8))
    n, _, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    x, y = map(int, ce[1])
    cv2.imwrite(f"out/t7_{bits}.png", cv2.resize(view[y-70:y+70, x-70:x+70], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
json.dump(R, open("out/t7.json", "w"))

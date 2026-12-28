"""Task 6: only the smallest defects (0.4 mm chip depth, 0.4 mm pin-hole), 40 of each."""
import json, cv2, numpy as np
from strip import *
R = {}
def small(kind, seed):
    g = np.random.default_rng(seed); img = scene("ok", seed); px = lambda v: int(round(v*SS))
    base = scene("ok", seed, jitter=False); dx, dy = g.uniform(-1, 1, 2)   # same jitter as scene()
    i = int(g.integers(10)); x, y = CENTRES[i][0]+dx, CENTRES[i][1]+dy
    if kind == "chip":
        a = g.uniform(0, 2*np.pi); d = 4+1.0-0.4
        cv2.circle(img, (px(x+d*np.cos(a)), px(y+d*np.sin(a))), px(1.0), 112, -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (px(g.uniform(30, 90)+dx), px(70+dy)), px(0.2), 40, -1, cv2.LINE_AA)
    return img
for name, mmpp in [("0.3MP", 0.1875), ("2MP", 0.075), ("6MP", 0.045)]:
    gold = golden(mmpp)
    R[name] = {k: sum(inspect(capture(small(k, 500+i), mmpp, seed=i), gold, mmpp) for i in range(40)) for k in ("chip", "pinhole")}
    R[name]["good_rejected"] = sum(inspect(capture(scene("ok", 500+i), mmpp, seed=i), gold, mmpp) for i in range(40))
    print(name, R[name])
json.dump(R, open("out/t6s.json", "w"))

"""Task 6: three sampling rates, INTER_NEAREST versus INTER_AREA."""
import json, os, time, cv2, numpy as np
from strip import *
os.makedirs("out", exist_ok=True); R = {}
# 3000 x 2000 is 3:2, so 0.045 mm/px (2667 x 2000) is needed to cover the whole 90 mm
for name, mmpp, W, H in [("0.3MP", 0.1875, 640, 480), ("2MP", 0.075, 1600, 1200), ("6MP", 0.045, 3000, 2000)]:
    r = dict(mmpp=mmpp, px04=round(0.4/mmpp, 1), MB=round(W*H*3/1e6, 2), MBps=round(W*H*3*13.4/1e6, 1),
             TB30_colour=round(W*H*3*3.456e6/1e12, 1))
    for interp, tag in [(cv2.INTER_AREA, "area"), (cv2.INTER_NEAREST, "near")]:
        gold = golden(mmpp, interp=interp); res = []; ms = []; png = []
        for i, k, s in dataset():
            img = capture(s, mmpp, seed=i, interp=interp)
            t = time.perf_counter(); rej = inspect(img, gold, mmpp); ms.append(1000*(time.perf_counter()-t))
            res.append((k, rej))
            if i < 5: png.append(len(cv2.imencode(".png", img)[1]))
        r[tag] = score(res); r[tag]["ms"] = round(float(np.median(ms)), 1)
        r["png_MB_grey"] = round(float(np.mean(png))/1e6, 3)
        img = capture(scene("chip", 103), mmpp, interp=interp)
        x, y = int(15/mmpp), int(20/mmpp); w = int(90/mmpp); h = int(22/mmpp)
        cv2.imwrite(f"out/t6_{name}_{tag}.png", cv2.resize(img[y:y+h, x:x+w], (900, 220), interpolation=cv2.INTER_NEAREST))
        # size error: measured tablet diameter from area
        g = capture(scene("ok", 5), mmpp, interp=interp)
        n, _, st, c = cv2.connectedComponentsWithStats((g > 190).astype(np.uint8))
        d = [2*np.sqrt(a*mmpp**2/np.pi) for a in st[1:, 4] if a*mmpp**2 > 30]
        r[tag]["diam_err"] = round(float(np.mean(np.abs(np.array(d)-8))), 3)
    R[name] = r; print(name, r)
json.dump(R, open("out/t6.json", "w"))

"""Task 9: three complete front-end configurations on the same 100 strips."""
import json, os, time, cv2, numpy as np
from strip import *
os.makedirs("out", exist_ok=True); R = {}
CFG = {"A": dict(mmpp=0.1875, blur_mm=1.6, ambient=True, bits=8, ext=".jpg"),
       "B": dict(mmpp=0.075, blur_mm=0.04, ambient=False, bits=8, ext=".png"),
       "C": dict(mmpp=0.045, blur_mm=0.04, ambient=False, bits=12, ext=".png")}
for name, c in CFG.items():
    gold = golden(c["mmpp"], blur_mm=c["blur_mm"]); res = []; ms = []; size = []
    for i, k, s in dataset():
        raw = capture(s, c["mmpp"], c["blur_mm"], ambient=c["ambient"], bits=c["bits"], seed=i)
        t = time.perf_counter()
        buf = cv2.imencode(c["ext"], raw)[1]                      # storage is part of the latency
        img = raw.astype(np.float32)*(255/4095 if c["bits"] == 12 else 1)
        rej = inspect(img, gold, c["mmpp"]); ms.append(1000*(time.perf_counter()-t))
        res.append((k, rej)); size.append(len(buf))
    R[name] = dict(score(res), ms=round(float(np.median(ms)), 1), max_ms=round(max(ms), 1),
                   MB=round(float(np.mean(size))/1e6, 3), TB30=round(float(np.mean(size))*3.456e6/1e12, 2))
    print(name, R[name])
json.dump(R, open("out/t9.json", "w"))

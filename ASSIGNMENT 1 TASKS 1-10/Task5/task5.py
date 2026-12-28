"""Task 5: motion blur, rolling-shutter skew, flicker and line-scan simulation."""
import json, os, cv2, numpy as np
from strip import *
os.makedirs("out", exist_ok=True)
V = 400.0; PIX = 0.075; R = {}
gold = golden(PIX)
for e in (0.1, 1, 4):                                           # exposure in ms
    gold_e = golden(PIX, blur_mm=V*e/1000)
    res = [(k, inspect(capture(s, PIX, blur_mm=V*e/1000, seed=i), gold_e, PIX)) for i, k, s in dataset()]
    R[f"exp_{e}"] = dict(score(res), blur_mm=V*e/1000, blur_px=round(V*e/1000/PIX, 2))
    cv2.imwrite(f"out/t5_blur_{e}.png", capture(scene("chip", 103), PIX, blur_mm=V*e/1000)[200:620, 150:1100])

def rolling(img, readout_ms, pix):
    """Row r is read r/rows * readout later, by which time the strip has moved."""
    h, w = img.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    shift = V*readout_ms/1000/pix * y/h
    return cv2.remap(img, x, y - shift, cv2.INTER_LINEAR, borderValue=45)

def flicker(img, readout_ms, depth=0.3):
    t = np.linspace(0, readout_ms/1000, img.shape[0])[:, None]
    return np.clip(img*(1 + depth*np.sin(2*np.pi*100*t)), 0, 255).astype(np.uint8)

def linescan(scene_img, speed_error):
    """Stack one row per line trigger; the trigger assumes the nominal speed."""
    rows = []
    for k in range(int(90/PIX*1.2)):
        y_mm = k*PIX*(1+speed_error)
        if y_mm >= 90: break
        rows.append(scene_img[int(y_mm*SS)])
    return cv2.resize(np.array(rows), (int(120/PIX), len(rows)), interpolation=cv2.INTER_AREA)

def length(img):                                                 # strip length along the belt, mm
    col = img[:, int(17/PIX)]; return round(float((col > 100).sum())*PIX, 1)

frame = capture(scene("ok", 1, jitter=False), PIX)
rs = flicker(rolling(frame.astype(np.float32), 30, PIX), 30)
cv2.imwrite("out/t5_global.png", frame); cv2.imwrite("out/t5_rolling.png", rs)
R["len_global"] = length(frame)
R["len_rolling"] = length(rolling(frame, 30, PIX))
s = scene("ok", 1, jitter=False)
for name, err in [("sync", 0.0), ("fast", 0.10), ("slow", -0.10)]:
    ls = np.clip(linescan(s, err), 0, 255).astype(np.uint8)
    cv2.imwrite(f"out/t5_line_{name}.png", ls); R[f"len_{name}"] = length(ls)
R["line_rate"] = round(V/PIX)
print(R); json.dump(R, open("out/t5.json", "w"))

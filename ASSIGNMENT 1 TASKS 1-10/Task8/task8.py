"""Task 8: projection sums, lens calibration and illumination correction."""
import json, os, cv2, numpy as np
from strip import *
os.makedirs("out", exist_ok=True); PIX = 0.075; R = {}
sw, fov, wd, h = 7.2, 120.0, 300.0, 6.0              # assumed 1/1.8" sensor, 7.2 mm wide
m = sw/fov
R["f_pinhole"] = round(sw*wd/fov, 2); R["f_thinlens"] = round(wd*m/(1+m), 2)
R["scale_err_pct"] = round(100*(wd/(wd-h)-1), 2)
R["tablet_err_mm"] = round(8*(wd/(wd-h)-1), 3); R["strip_err_mm"] = round(90*(wd/(wd-h)-1), 2)

# chessboard calibration: render views through a known distorted pinhole camera
K = np.array([[2400, 0, 640], [0, 2400, 480], [0, 0, 1]], float); D = np.array([-0.15, 0.05, 0, 0, 0])
sq, nx, ny = 8.0, 10, 7
board = np.zeros(((ny+2)*80, (nx+2)*80), np.uint8) + 255
for j in range(ny+1):
    for i in range(nx+1):
        if (i+j) % 2 == 0: board[(j+1)*80-40:(j+2)*80-40, (i+1)*80-40:(i+2)*80-40] = 0
obj = np.zeros((nx*ny, 3), np.float32); obj[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)*sq
u, v = np.meshgrid(np.arange(1280), np.arange(960))
und = cv2.undistortPoints(np.dstack([u, v]).reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
rays = np.c_[und, np.ones(len(und))]
g = np.random.default_rng(3); op, ip = [], []
for n in range(15):
    rv = g.uniform(-0.3, 0.3, 3); tv = np.array([-36+g.uniform(-8, 8), -24+g.uniform(-8, 8), 300+g.uniform(-20, 20)])
    Rm = cv2.Rodrigues(rv)[0]
    a = rays @ Rm; b = Rm.T @ tv                                        # ray/plane intersection
    t = b[2]/a[:, 2]; P = a*t[:, None] - b
    mx = ((P[:, 0]/sq+1)*80+40-0).astype(np.float32).reshape(960, 1280)
    my = ((P[:, 1]/sq+1)*80+40-0).astype(np.float32).reshape(960, 1280)
    view = cv2.remap(board, mx, my, cv2.INTER_LINEAR, borderValue=255)
    view = cv2.GaussianBlur(view, (3, 3), 0.7)
    ok, c = cv2.findChessboardCorners(view, (nx, ny))
    if ok:
        c = cv2.cornerSubPix(view, c, (5, 5), (-1, -1), (3, 30, 0.001)); op.append(obj); ip.append(c)
        if n == 0: cv2.imwrite("out/t8_board.png", cv2.drawChessboardCorners(cv2.cvtColor(view, 8), (nx, ny), c, ok))
rms, Ke, De, _, _ = cv2.calibrateCamera(op, ip, (1280, 960), None, None)
R.update(views=len(op), rms=round(rms, 3), fx=round(float(Ke[0, 0]), 1), k1=round(float(De.ravel()[0]), 3))

# illumination: non-uniformity and correction
yy, xx = np.mgrid[0:1200, 0:1600].astype(np.float32)
fields = {"A ambient": np.linspace(0.75, 1.15, 1600, dtype=np.float32)*np.ones((1200, 1), np.float32),
          "B dome": 1-0.04*(((xx-800)/800)**2+((yy-600)/800)**2),
          "C dome+telecentric": 1-0.03*(((xx-800)/800)**2+((yy-600)/800)**2)}
for k, f in fields.items():
    R["nonuni "+k] = round(float((f.max()-f.min())/(f.max()+f.min())*100), 1)
    cv2.imwrite(f"out/t8_illum_{k[0]}.png", cv2.applyColorMap(np.uint8((f-0.7)/0.5*255), cv2.COLORMAP_JET)[::4, ::4])

def flatfield(img, white):
    return np.clip(img.astype(np.float32)/(white.astype(np.float32)+1)*white.mean(), 0, 255)

def homomorphic(img):
    """log f = log i + log r: remove the slowly varying log i with a wide Gaussian."""
    L = np.log1p(img.astype(np.float32)); low = cv2.GaussianBlur(L, (0, 0), 150)
    return np.clip(np.expm1(L-low+low.mean()), 0, 255).astype(np.float32)

gold = golden(PIX); white = capture(np.full((int(90*SS), int(120*SS)), 180, np.float32), PIX, ambient=False, noise=0)
white = np.uint8(white*np.linspace(0.75, 1.15, 1600))                  # blank card under the same hall light
for name, fn in [("none", lambda x: x), ("flat_field", lambda x: flatfield(x, white)),
                 ("homomorphic", homomorphic)]:
    gd = gold if name == "flat_field" else fn(gold)   # the reference is already evenly lit
    res = [(k, inspect(fn(capture(s, PIX, ambient=True, seed=i)), gd, PIX)) for i, k, s in dataset()]
    R[name] = score(res)
    cv2.imwrite(f"out/t8_{name}.png", np.uint8(fn(capture(scene("ok", 7), PIX, ambient=True, seed=7)))[::2, ::2])
R["dome"] = score([(k, inspect(capture(s, PIX, seed=i), gold, PIX)) for i, k, s in dataset()])
print(R); json.dump(R, open("out/t8.json", "w"))

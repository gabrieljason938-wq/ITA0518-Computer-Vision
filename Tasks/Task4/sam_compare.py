"""Optional part of Task 4: SAM 2 on the same images.  pip install ultralytics  (downloads sam2_t.pt)."""
import time, cv2
from ultralytics import SAM
from common import make_strip
model = SAM("sam2_t.pt")
kinds = ["ok","missing","broken","ok","missing"]*2
for i,k in enumerate(kinds):
    img,_ = make_strip(4000+i,k)
    t = time.perf_counter(); r = model(img, verbose=False)[0]; s = time.perf_counter()-t
    areas = [] if r.masks is None else r.masks.data.sum((1,2)).tolist()
    n = sum(2000 < a < 3800 for a in areas)          # keep tablet-sized masks only
    print(f"strip {i+1} ({k}): tablets={n}  seconds={s:.2f}")
    cv2.imwrite(f"sam_{i+1}.png", r.plot())

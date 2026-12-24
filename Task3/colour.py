"""Task 3: tablet colour classification in BGR, HSV and L*a*b*."""
import os, time, csv, cv2, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
NAMES = ["white","yellow","pink"]

def patches(light, glare):
    """30 strips x 10 tablets; returns 20 x 20 centre patches and labels."""
    P,y = [],[]
    for i in range(30):
        img,_ = make_strip(7000+i, "ok", NAMES[i%3], light, glare)
        for x,cy in CENTRES:
            P.append(img[cy-10:cy+10, x-10:x+10].copy()); y.append(i%3)
    return P, np.array(y)

def by_bgr(p):
    b,g,r = np.median(p.reshape(-1,3),0)
    if b > 195: return 0
    return 1 if g - b > 80 else 2

def by_hsv(p):
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float)
    keep = h[(h[:,2]>40) & (h[:,2]<250)]
    if len(keep)==0: keep = h
    s = np.median(keep[:,1])
    if s < 45: return 0
    ang = keep[:,0]*np.pi/90                      # circular mean handles 0/180 wrap-around
    hue = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)/2
    return 1 if 15 <= hue <= 40 else 2

REF = {n: cv2.cvtColor(np.uint8([[COLOURS[n]]]), cv2.COLOR_BGR2LAB)[0,0].astype(float) for n in NAMES}
def by_lab(p):
    lab = np.median(cv2.cvtColor(p, cv2.COLOR_BGR2LAB).reshape(-1,3),0)
    # a*, b* only, so lightness changes are ignored (OpenCV stores a,b offset by 128)
    return int(np.argmin([np.hypot(*(lab[1:]-REF[n][1:])) for n in NAMES]))

def array_demo():
    img = make_strip(1)[0]
    a, b = np.full((1,1),200,np.uint8), np.full((1,1),100,np.uint8)
    lines = [f"shape = {img.shape}, dtype = {img.dtype}",
             f"img[248, 216] (row, col) = point x=216, y=248 -> BGR {img[248,216].tolist()}",
             f"bytes = {img.nbytes} = 720 x 960 x 3 x 8 bits / 8",
             f"cv2.add(200,100) = {int(cv2.add(a,b)[0,0])},  numpy 200+100 = {int((a+b)[0,0])}"]
    open("results/array_view.txt","w").write("\n".join(lines)); print("\n".join(lines))
    return lines

def main():
    os.makedirs("results", exist_ok=True)
    conds = [("normal",1.0,False),("half light",0.5,False),("glare",1.0,True),("double light",2.0,False)]
    methods = [("BGR",by_bgr),("HSV",by_hsv),("Lab",by_lab)]
    table = []
    for cn,L,g in conds:
        P,y = patches(L,g)
        for mn,fn in methods:
            t = time.perf_counter(); pred = np.array([fn(p) for p in P]); us = (time.perf_counter()-t)/len(P)*1e6
            table.append([cn,mn,round(float((pred==y).mean())*100,1),round(us,1)])
        P_ = [np.median(p.reshape(-1,3),0) for p in P]
        if cn in ("normal","half light"):
            arr = np.uint8([P_])
            hsv = cv2.cvtColor(arr,cv2.COLOR_BGR2HSV)[0]; lab = cv2.cvtColor(arr,cv2.COLOR_BGR2LAB)[0]
            fig,ax = plt.subplots(1,3,figsize=(12,3.6))
            for i,n in enumerate(NAMES):
                for axis,data,ix in zip(ax,[arr[0],hsv,lab],[(2,1),(0,1),(1,2)]):
                    axis.scatter(data[y==i,ix[0]], data[y==i,ix[1]], s=14, label=n, c=["grey","gold","deeppink"][i])
            for axis,t,xl,yl in zip(ax,["BGR","HSV","L*a*b*"],["R","H","a*"],["G","S","b*"]):
                axis.set_title(f"{t}, {cn}"); axis.set_xlabel(xl); axis.set_ylabel(yl)
            ax[0].legend(); plt.tight_layout(); plt.savefig(f"results/scatter_{cn.replace(' ','_')}.png",dpi=150); plt.close()
    P,y = patches(1.0,False)
    swapped = np.mean([by_bgr(p[...,::-1]) == t for p,t in zip(P,y)])*100
    def true_lab(bgr):                                     # CIE units for Delta E
        return cv2.cvtColor(np.float32([[bgr]])/255, cv2.COLOR_BGR2LAB)[0,0]
    for k,n in enumerate(NAMES):
        for cn,L in [("normal",1.0),("half light",0.5)]:
            Q,t = patches(L,False)
            d = [np.linalg.norm(true_lab(np.median(p.reshape(-1,3),0))-true_lab(COLOURS[n])) for p,l in zip(Q,t) if l==k]
            print("DeltaE", n, cn, round(float(np.mean(d)),1))
    with open("results/accuracy.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["condition","space","accuracy_%","us_per_tablet"]); w.writerows(table)
    for r in table: print(r)
    print("BGR rules on RGB-ordered data:", swapped)
    return table, swapped, array_demo()

if __name__ == "__main__": main()

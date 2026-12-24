"""Task 4: 4-, 8- and m-connectivity for tablet counting, plus De, D4, D8 distances."""
import os, csv, time, cv2, numpy as np
from common import *

def m_label(b):
    """Own labelling with union-find. Diagonal pixels are joined only when they share no 4-neighbour."""
    H,W = b.shape; par = {}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    fg = [(int(r),int(c)) for r,c in zip(*np.nonzero(b))]
    on = set(fg)
    for p in fg: par[p] = p
    for r,c in fg:
        nb = [(r,c-1),(r-1,c)]
        for dc in (-1,1):
            if (r-1,c+dc) in on and (r-1,c) not in on and (r,c+dc) not in on: nb.append((r-1,c+dc))
        for q in nb:
            if q in on: par[find(q)] = find((r,c))
    lab = np.zeros((H,W),np.int32); ids = {}
    for p in fg: lab[p] = ids.setdefault(find(p), len(ids)+1)
    return len(ids), lab

def count(b, method, min_area=0):
    if method == "m":
        n,lab = m_label(b); areas = np.bincount(lab.ravel())[1:]
    else:
        n,lab,st,_ = cv2.connectedComponentsWithStats(b, connectivity=method)
        areas = st[1:, cv2.CC_STAT_AREA]
    return int((areas >= max(min_area,1)).sum()), lab, areas

def patterns():
    z = lambda: np.zeros((12,12),np.uint8)
    p = {}
    a = z(); [a.__setitem__((i,i),255) for i in range(2,10)]; p["diagonal line"] = (a,1)
    a = z(); a[1:6,1:6]=255; a[6:11,6:11]=255; p["corner-touching squares"] = (a,2)
    a = z(); a[1:11:2,1:11:2]=255; p["isolated noise pixels"] = (a,25)
    a = z(); a[3,3]=a[3,4]=a[4,4]=255; p["double path (L of 3)"] = (a,1)
    a = z(); a[2:5,2:5]=255; a[7:10,7:10]=255; p["two separate squares"] = (a,2)
    a = np.zeros((40,40),np.uint8)                      # thin crescent left by a broken tablet
    cv2.ellipse(a,(20,20),(15,15),0,20,250,255,1,cv2.LINE_8); p["thin crescent"] = (a,1)
    return p

def segment(img):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img,(5,5),0), cv2.COLOR_BGR2HSV)
    m = ((hsv[...,1]>60)&(hsv[...,2]>50)) | (hsv[...,2]>165)
    cav = np.zeros(m.shape, np.uint8)                   # look only inside the 10 known cavities
    for c in CENTRES: cv2.circle(cav, c, 41, 1, -1)
    m = m & (cav > 0)
    return cv2.morphologyEx(m.astype(np.uint8)*255, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))

def main():
    os.makedirs("results", exist_ok=True)
    syn = []
    for name,(b,truth) in patterns().items():
        syn.append([name,truth]+[count(b,m)[0] for m in (4,8,"m")])
    real, times, masks = [], {4:[],8:[],"m":[]}, None
    kinds = ["ok","missing","broken","ok","missing"]*2
    for i,k in enumerate(kinds):
        img,lab_ = make_strip(4000+i,k)
        b = segment(img); truth = 10 - lab_.count("missing")   # a chipped tablet is still one object
        row = [f"strip {i+1} ({k})", truth]
        for m in (4,8,"m"):
            t = time.perf_counter(); n,lab,areas = count(b,m,800); times[m].append((time.perf_counter()-t)*1000)
            row.append(n)
            if m==8:
                intact = int(((areas>2950)&(areas<3450)).sum()); 
                col = cv2.applyColorMap((lab*23%255).astype(np.uint8), cv2.COLORMAP_HSV); col[lab==0]=0
                if i<3: cv2.imwrite(f"results/labelled_{i+1}.png", col)
        row.append(intact); real.append(row); cv2.imwrite(f"results/binary_{i+1}.png", b)
    # distances on two neighbouring tablets
    img,_ = make_strip(11,"ok",glare=False); b = segment(img)
    cnts,_ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted([c[:,0,:] for c in cnts if cv2.contourArea(c)>800], key=lambda c:(c[:,1].mean()//150, c[:,0].mean()))
    A,B = cnts[0].astype(float), cnts[1].astype(float)
    metrics = {"De": lambda d: np.hypot(d[...,0],d[...,1]), "D4": lambda d: np.abs(d).sum(-1), "D8": lambda d: np.abs(d).max(-1)}
    dist = []
    cen = A.mean(0)
    for nm,f in metrics.items():
        gap = f(A[:,None]-B[None]).min()/PPM
        row = A[np.abs(A[:,1]-np.round(cen[1])) < 0.5]        # horizontal chord through the centre
        diam_h = f(row[row[:,0].argmax()]-row[row[:,0].argmin()])/PPM
        v = A-cen; u = np.array([1,1])/np.sqrt(2)
        diam_d = f(A[(v@u).argmax()]-A[(v@u).argmin()])/PPM
        dist.append([nm, round(float(diam_h),2), round(float(diam_d),2), round(float(gap),2)])
    with open("results/counts.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(["case","true","n4","n8","m","intact_by_area"]); w.writerows(syn); w.writerows(real)
    ms = {str(k): round(float(np.mean(v)),2) for k,v in times.items()}
    print(syn, real, dist, ms, sep="\n")
    return syn, real, dist, ms

if __name__ == "__main__": main()

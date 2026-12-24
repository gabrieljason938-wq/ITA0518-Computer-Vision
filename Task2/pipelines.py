"""Task 2: low-only, low+mid, and low+mid+high pipelines on the same labelled strips."""
import os, csv, time, cv2, numpy as np
from common import *

def low_prep(img):                                   # LOW: image -> image
    g = cv2.GaussianBlur(img, (5,5), 0)
    return g, cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), cv2.cvtColor(g, cv2.COLOR_BGR2HSV)

def pipeline_A(img, thr):
    _, gray, _ = low_prep(img)
    dark = cv2.threshold(gray[120:600,120:840], 125, 255, cv2.THRESH_BINARY_INV)[1]
    return "defective" if cv2.countNonZero(dark) > thr else "ok"

def features(img):                                   # MID: image -> feature vectors
    _, gray, hsv = low_prep(img)
    found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1.2, 80, param1=60, param2=14, minRadius=28, maxRadius=46)
    found = [] if found is None else found[0]
    out = []
    for (ex,ey) in CENTRES:                          # match circles to the 10 known cavities
        near = [c for c in found if np.hypot(c[0]-ex, c[1]-ey) < 16]
        x,y = (int(near[0][0]), int(near[0][1])) if near else (ex,ey)
        roi = hsv[y-40:y+41, x-40:x+41]
        m = (((roi[...,1]>60)&(roi[...,2]>50)) | (roi[...,2]>160*min(1, np.median(gray)/45))).astype(np.uint8)*255
        disc = np.zeros_like(m); cv2.circle(disc,(40,40),37,255,-1); m &= disc
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        cnts,_ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = circ = 0
        if cnts:
            c = max(cnts, key=cv2.contourArea); area = cv2.contourArea(c)
            circ = 4*np.pi*area/max(cv2.arcLength(c,True),1)**2
        hh, ss, vv = cv2.mean(roi, m)[:3] if area else (0,0,0)
        ang = hh*np.pi/90
        out.append([area/3217, circ, np.cos(ang), np.sin(ang), ss/255, vv/255, len(near)])
    f = np.array(out, np.float32)
    rel = f[:,2:6] - np.median(f[:,2:6],0)           # colour compared with the rest of the strip
    return np.hstack([f[:,[0,1,6]], rel]).astype(np.float32)

def pipeline_B(img):
    for a,circ,_,*rel in features(img):
        if a < 0.3: return "missing"
        if a < 0.9 or circ < 0.8: return "broken"
        if np.hypot(rel[0],rel[1]) > 0.25 or abs(rel[2]) > 0.18: return "wrong_colour"
    return "ok"

CLASSES = ["ok","missing","broken","wrong_colour"]
def train_svm():
    X,y = [],[]
    for i in range(240):                             # training seeds never overlap the test seeds
        img,lab = make_strip(i, CLASSES[i%4], light=[0.7,1.0,1.2][(i//4)%3])
        X.extend(features(img)); y.extend(CLASSES.index(l) for l in lab)
    svm = cv2.ml.SVM_create(); svm.setKernel(cv2.ml.SVM_RBF); svm.setC(10); svm.setGamma(1.0)
    svm.train(np.array(X,np.float32), cv2.ml.ROW_SAMPLE, np.array(y))
    return svm

def pipeline_C(img, svm):                            # HIGH: features -> class + margin
    X = features(img)
    pred = svm.predict(X)[1].ravel().astype(int)
    return next((CLASSES[p] for p in pred if p), "ok")

def main():
    os.makedirs("results", exist_ok=True)
    # threshold for A is tuned on normal training strips only
    norm = []
    for i in range(30):
        g = low_prep(make_strip(300+i)[0])[1][120:600,120:840]
        norm.append(int((g<=125).sum()))
    thr = int(np.percentile(norm,95)); svm = train_svm(); svm.save("results/svm.xml")
    data = list(test_set(200, 2000))
    rows = []
    for key,fn in [("A",lambda i: pipeline_A(i,thr)), ("B",pipeline_B), ("C",lambda i: pipeline_C(i,svm))]:
        for name,img,lab,d,light in data:
            t = time.perf_counter(); p = fn(img); ms = (time.perf_counter()-t)*1000
            ok = (p=="ok")==(d=="ok") if key=="A" else p==d
            rows.append([key,name,d,light,p,int(ok),int(d!="ok" and p=="ok"),round(ms,2)])
    with open("results/decisions.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["pipeline","image","truth","light","predicted","correct","escape","ms"]); w.writerows(rows)
    summ = {}
    for k in "ABC":
        r = [x for x in rows if x[0]==k]
        s = {"acc": np.mean([x[5] for x in r]), "escapes": sum(x[6] for x in r),
             "ms": np.mean([x[7] for x in r]), "max_ms": max(x[7] for x in r)}
        for L in (0.7,1.0,1.2): s[f"acc_{L}"] = np.mean([x[5] for x in r if x[3]==L])
        summ[k] = s; print(k, {a: round(float(b),3) for a,b in s.items()})
    # extra check: reject if EITHER the mid-level rules or the SVM says defective
    res = [(d, pipeline_B(i)!="ok" or pipeline_C(i,svm)!="ok") for _,i,_,d,_ in data]
    summ["B_or_C"] = {"escapes": sum(d!="ok" and not r for d,r in res),
                      "false_rejects": sum(d=="ok" and r for d,r in res)}
    for k,p in [("B","B"),("C","C")]:
        summ[k]["false_rejects"] = sum(x[0]==p and x[2]=="ok" and x[4]!="ok" for x in rows)
    summ["A"]["false_rejects"] = sum(x[0]=="A" and x[2]=="ok" and x[4]!="ok" for x in rows)
    print("B_or_C", summ["B_or_C"], [(k,summ[k]["false_rejects"]) for k in "ABC"])
    img = make_strip(2002,"broken")[0]; g = low_prep(img)[1]
    cv2.imwrite("results/input.png", img)
    cv2.imwrite("results/low_threshold.png", cv2.threshold(g,125,255,cv2.THRESH_BINARY_INV)[1])
    return summ

if __name__ == "__main__": main()

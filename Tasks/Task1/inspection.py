"""Task 1: A manual, B enhancement-assisted, C automated rule-based inspection.
Usage:  python inspection.py auto        (runs C and writes images + results)
        python inspection.py manual NAME ROUND   (A: keys o=OK d=defective)
        python inspection.py aided NAME ROUND    (B: same, on the enhanced zoomed image)
        python inspection.py kappa       (agreement and time from the recorded decisions)"""
import sys, csv, time, glob, random, cv2, numpy as np
from common import *

def rule_based(img):
    """Return OK/DEFECTIVE. The batch colour is taken as the majority tablet colour."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # tablets are either saturated (yellow, pink) or very bright (white)
    mask = ((hsv[...,1] > 60) & (hsv[...,2] > 60)) | (hsv[...,2] > 165)
    mask = cv2.morphologyEx(mask.astype(np.uint8)*255, cv2.MORPH_OPEN, np.ones((7,7),np.uint8))
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tabs = [c for c in cnts if cv2.contourArea(c) > 800]
    good, hues = 0, []
    for c in tabs:
        a = cv2.contourArea(c)
        circ = 4*np.pi*a / cv2.arcLength(c,True)**2
        if 2800 < a < 3600 and circ > 0.82:
            good += 1
            m = np.zeros(mask.shape, np.uint8); cv2.drawContours(m,[c],-1,255,-1)
            hues.append(cv2.mean(hsv, m)[:2])
    if good != 10: return "DEFECTIVE"
    hs = np.array(hues)
    return "DEFECTIVE" if (np.abs(hs - np.median(hs,0)) > [12,45]).any() else "OK"

def enhance(img):
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return cv2.resize(g[100:620,100:860], None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)

def auto():
    import os; os.makedirs("images", exist_ok=True); os.makedirs("results", exist_ok=True)
    rows = []
    for run in (1,2):
        for name,img,lab,d,light in test_set(60):
            cv2.imwrite(f"images/{name}.png", img)
            t = time.perf_counter(); out = rule_based(img); ms = (time.perf_counter()-t)*1000
            rows.append([name, run, "OK" if d=="ok" else "DEFECTIVE", out, d, light, round(ms,2)])
    with open("results/C_auto.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["image","round","truth","decision","type","light","ms"]); w.writerows(rows)
    r1 = rows[:60]
    acc = np.mean([r[2]==r[3] for r in r1])
    fn = sum(r[2]=="DEFECTIVE" and r[3]=="OK" for r in r1)
    fp = sum(r[2]=="OK" and r[3]=="DEFECTIVE" for r in r1)
    spot = [rule_based(i) for _,i,_,_,_ in test_set(20, 5000, spots=True)]
    s = dict(accuracy=acc, missed=fn, false_reject=fp, ms=np.mean([r[6] for r in rows]),
             kappa=cohen([r[3] for r in r1],[r[3] for r in rows[60:]]),
             unseen_caught=spot.count("DEFECTIVE"), unseen_total=20)
    print(s); cv2.imwrite("results/enhanced_example.png", enhance(make_strip(1002,"broken")[0]))
    return s

def cohen(a,b):
    cats = set(a)|set(b); n = len(a)
    po = sum(x==y for x,y in zip(a,b))/n
    pe = sum((a.count(c)/n)*(b.count(c)/n) for c in cats)
    return 1.0 if pe == 1 else (po-pe)/(1-pe)

def record(mode, who, rnd):
    files = sorted(glob.glob("images/*.png"))[:30]
    random.seed(f"{who}{rnd}{mode}"); random.shuffle(files)
    with open(f"results/{mode}_{who}_{rnd}.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["image","decision","seconds"])
        for p in files:
            img = cv2.imread(p)
            cv2.imshow("o = OK, d = defective", enhance(img) if mode=="aided" else img)
            t = time.perf_counter(); k = 0
            while k not in (ord('o'), ord('d')): k = cv2.waitKey(0) & 0xFF
            w.writerow([p[-13:-4], "OK" if k==ord('o') else "DEFECTIVE", round(time.perf_counter()-t,2)])

def kappa():
    from itertools import combinations
    for mode in ("manual","aided"):
        data, secs = {}, []
        for p in glob.glob(f"results/{mode}_*.csv"):
            who, rnd = p[:-4].split("_")[1:]
            rows = list(csv.DictReader(open(p)))
            data[who,rnd] = {r["image"]: r["decision"] for r in rows}
            secs += [float(r["seconds"]) for r in rows]
        if not data: print(mode, ": no decisions recorded yet"); continue
        for (k1,v1),(k2,v2) in combinations(sorted(data.items()),2):
            kind = "intra" if k1[0]==k2[0] else ("inter" if k1[1]==k2[1] else None)
            if kind:
                keys = sorted(v1)
                print(mode, kind, k1, k2, "kappa =", round(cohen([v1[i] for i in keys],[v2[i] for i in keys]),3))
        print(mode, "mean seconds per strip:", round(np.mean(secs),2))

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "auto"
    if cmd == "auto": auto()
    elif cmd == "kappa": kappa()
    else: record(cmd, sys.argv[2], sys.argv[3])

"""Optional part of Task 3: DINOv2 embeddings on the same tablets.  pip install torch  (downloads weights)."""
import torch, cv2, numpy as np
from colour import patches
model = torch.hub.load("facebookresearch/dinov2","dinov2_vits14").eval()
def embed(P):
    mean, std = np.float32([.485,.456,.406]), np.float32([.229,.224,.225])
    x = np.stack([(cv2.resize(p[...,::-1].copy(),(224,224)).astype(np.float32)/255-mean)/std for p in P])
    with torch.no_grad(): return model(torch.from_numpy(x.transpose(0,3,1,2))).numpy()
P,y = patches(1.0, False); E = embed(P)
proto = np.stack([E[y==k][:10].mean(0) for k in range(3)])   # 10 reference tablets per colour
for name,L in [("normal",1.0),("half light",0.5)]:
    Q,t = patches(L,False); F = embed(Q)
    pred = np.argmax((F/np.linalg.norm(F,axis=1,keepdims=True)) @ (proto/np.linalg.norm(proto,axis=1,keepdims=True)).T,1)
    print(name, "accuracy", (pred==t).mean())

"""Task 1 vision-language check with Florence-2 on 10 images, 3 repeats each.
Needs: pip install torch transformers pillow einops timm  (downloads the model on first run)."""
import time, glob, csv, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

name = "microsoft/Florence-2-base"
model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True).eval()
proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
PROMPT = "<MORE_DETAILED_CAPTION>"     # fixed for every image

with open("results/vlm.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["image","repeat","answer","seconds"])
    for p in sorted(glob.glob("images/*.png"))[:10]:
        img = Image.open(p).convert("RGB")
        for rep in range(3):
            t = time.perf_counter()
            x = proc(text=PROMPT, images=img, return_tensors="pt")
            out = model.generate(input_ids=x["input_ids"], pixel_values=x["pixel_values"], max_new_tokens=128, do_sample=False)
            w.writerow([p, rep, proc.batch_decode(out, skip_special_tokens=True)[0], round(time.perf_counter()-t,2)])
# Read each answer and mark it OK / DEFECTIVE / UNCLEAR by hand before comparing with A, B, C.

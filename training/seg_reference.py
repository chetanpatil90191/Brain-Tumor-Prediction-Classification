"""Reference (numpy/OpenCV) implementation of the skull-stripped lesion mask used in
src/lib/imageProcessing.ts. Dumps training/seg_reference.json (gray inputs + masks) for
scripts/seg-check.mjs. Needs the dataset folders next to the project, like train.py."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent

S=224
def to_gray(rgb,interp):
    h,w=rgb.shape[:2]; sc=S/max(w,h); dw,dh=max(1,round(w*sc)),max(1,round(h*sc))
    canvas=np.zeros((S,S,3),np.uint8); r=cv2.resize(rgb,(dw,dh),interpolation=interp)
    ox,oy=(S-dw)//2,(S-dh)//2; canvas[oy:oy+dh,ox:ox+dw]=r
    g=(canvas[...,0]*0.299+canvas[...,1]*0.587+canvas[...,2]*0.114).astype(np.int32)
    return g,canvas
def otsu(vals):
    hist=np.bincount(vals.ravel(),minlength=256).astype(np.float64)
    total=hist.sum()
    if total==0: return 127
    ws=(np.arange(256)*hist).sum(); sb=0; wb=0; best=-1; bt=127
    for t in range(256):
        wb+=hist[t]
        if wb==0: continue
        wf=total-wb
        if wf==0: break
        sb+=t*hist[t]; mb=sb/wb; mf=(ws-sb)/wf
        bw=wb*wf*(mb-mf)**2
        if bw>best: best=bw; bt=t
    return bt
def largest(mask):
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    if n<=1: return lab,[],-1
    sizes=stats[1:,cv2.CC_STAT_AREA].tolist()
    return lab,sizes,int(np.argmax(sizes))+1
def morph(mask,r,dilate):
    k=np.ones((2*r+1,2*r+1),np.uint8)
    f=cv2.dilate if dilate else cv2.erode
    return f(mask.astype(np.uint8),k,borderType=cv2.BORDER_REPLICATE)
def segment(g):
    tot=g.size
    ht=otsu(g); head=(g>ht).astype(np.uint8)
    lab,sizes,best=largest(head)
    hb=sizes[best-1] if best>0 else 0
    if hb>tot*0.85 or hb<tot*0.02: head=np.ones_like(head)
    else: head=(lab==best).astype(np.uint8)
    hp=int(head.sum())
    it=otsu(g[head==1])
    cand=((head==1)&(g>it)).astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(cand,connectivity=8)
    chosen=-1; cs=0
    for l in range(1,n):
        s=stats[l,cv2.CC_STAT_AREA]
        if (hp>0 and s>hp*0.6) or s<tot*0.0015: continue
        if s>cs: cs=s; chosen=l
    mask=(lab==chosen).astype(np.uint8) if chosen>=0 else np.zeros_like(cand)
    if chosen>=0:
        mask=morph(mask,2,True); mask=morph(mask,2,False)
    return dict(mask=mask,head=head,cand=cand,head_thr=ht,inner_thr=it,head_px=hp)
def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)

def fill_holes(m):
    h, w = m.shape
    flood = np.pad(m, 1).astype(np.uint8) * 1
    ff = flood.copy(); cv2.floodFill(ff, None, (0, 0), 2)
    return np.where(ff[1:-1, 1:-1] == 2, 0, 1).astype(np.uint8)

def segment2(g,erode_frac=0.05,closing=5):
    """Skull-strip variant: fill head, erode inward to drop scalp/skull rim, Otsu inside brain only."""
    tot=g.size
    ht=otsu(g); head=(g>ht).astype(np.uint8)
    lab,sizes,best=largest(head)
    hb=sizes[best-1] if best>0 else 0
    if hb>tot*0.85 or hb<tot*0.02: head=np.ones_like(head)
    else: head=(lab==best).astype(np.uint8)
    # close + fill holes so the head is solid
    head=cv2.erode(cv2.dilate(head,disk(closing)),disk(closing))
    filled=fill_holes(head)
    hp=int(filled.sum())
    r=max(2,int(round(np.sqrt(max(hp,1)/np.pi)*erode_frac*3)))
    brain=cv2.erode(filled,disk(r))
    if brain.sum()<tot*0.02: brain=filled
    bp=int(brain.sum())
    it=otsu(g[brain==1]); cand=((brain==1)&(g>it)).astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(cand,connectivity=8)
    chosen=-1;cs=0
    for l in range(1,n):
        s=stats[l,cv2.CC_STAT_AREA]
        if s>bp*0.4 or s<tot*0.0015: continue
        if s>cs: cs=s;chosen=l
    mask=(lab==chosen).astype(np.uint8) if chosen>=0 else np.zeros_like(cand)
    if chosen>=0: mask=morph(morph(mask,2,True),2,False)
    return dict(mask=mask,head=filled,brain=brain,cand=cand,head_thr=ht,inner_thr=it,head_px=hp,erode_r=r)

if __name__ == "__main__":
    out = []
    for c in ["Glioma", "Meningioma", "Normal", "Pituitary"]:
        folder = next(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("512") and c in p.name)
        for f in sorted(folder.rglob("*.jpg"))[10:12]:
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            g, _ = to_gray(rgb, cv2.INTER_LINEAR)
            r = segment2(g)
            out.append({"file": f.name, "gray": g.ravel().tolist(), "mask": "".join(map(str, r["mask"].ravel().tolist())), "inner": int(r["inner_thr"])})
    (ROOT / "training" / "seg_reference.json").write_text(json.dumps(out))
    print("wrote", len(out), "cases")

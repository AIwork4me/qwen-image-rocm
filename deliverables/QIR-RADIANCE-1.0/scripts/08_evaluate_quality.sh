#!/bin/bash
# 08_evaluate_quality.sh -- paired image metrics (PSNR/SSIM); no images => BLOCKED.
source "$(dirname "$0")/_common.sh"
: "${IMAGES_DIR:=$QIR_HOME/../evidence/R07/generated_images}"
: "${BASELINE_DIR:=$QIR_HOME/../evidence/R06/comfyui_images}"
if [ ! -d "$IMAGES_DIR" ] || [ -z "$(ls -A "$IMAGES_DIR" 2>/dev/null)" ]; then
  log "BLOCKED: no generated images in $IMAGES_DIR (R07 NOT_RUN)."
  exit 31
fi
if [ ! -d "$BASELINE_DIR" ] || [ -z "$(ls -A "$BASELINE_DIR" 2>/dev/null)" ]; then
  log "BLOCKED: no paired baseline images in $BASELINE_DIR."
  exit 31
fi
python3 - "$IMAGES_DIR" "$BASELINE_DIR" "$QIR_LOG_DIR/quality.csv" <<'PY'
import sys, pathlib, csv
try:
    from PIL import Image
    import numpy as np
except Exception as e:
    print("missing PIL/numpy:", e); sys.exit(33)
a,b,out = map(pathlib.Path, sys.argv[1:4])
rows=[]
for p in sorted(a.glob("*.png")):
    q=b/p.name
    if not q.exists(): continue
    x=np.asarray(Image.open(p).convert("RGB"),dtype=np.float64)
    y=np.asarray(Image.open(q).convert("RGB"),dtype=np.float64)
    if x.shape!=y.shape: continue
    mse=((x-y)**2).mean()
    psnr=99.0 if mse==0 else 10*np.log10(255.0**2/mse)
    rows.append((p.name,psnr))
with out.open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["image","psnr_db"]); w.writerows(rows)
print("wrote",out,len(rows),"pairs")
PY
log "08 DONE (PSNR only; SSIM/LPIPS/CLIP/OCR still required)"

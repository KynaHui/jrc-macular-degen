#!/bin/bash
# Stage 3: RETFound in the stage 1 tables. MARIO: OCT weights. DRAC: DINOv2 and MAE color-photo weights.
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
$P scripts/extract_features.py --dataset mario --model retfound_oct || exit 1
for m in retfound_dinov2 retfound_cfp; do $P scripts/extract_features.py --dataset drac --model $m || exit 1; done
for t in two three; do for me in logreg ncm; do
  $P scripts/fewshot.py --dataset mario --task $t --model retfound_oct --method $me || exit 1
  for m in retfound_dinov2 retfound_cfp; do $P scripts/fewshot.py --dataset drac --task $t --model $m --method $me || exit 1; done
done; done
$P scripts/summarize.py
echo STAGE3 RETFOUND DONE

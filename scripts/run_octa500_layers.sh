#!/bin/bash
# OCTA-500 3 mm, normal against disease: the three depth layers alone and joined (plan of 2026-11-29, part 3.1).
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
$P scripts/index_octa500.py || exit 1
M="dinov3_l_sat dinov3_l_lvd dinov2_l biomedclip"
for m in $M; do
  for lay in full ilm opl; do $P scripts/extract_features.py --dataset octa500_$lay --model $m || exit 1; done
  $P scripts/join_slabs.py --model $m || exit 1
  for v in full ilm opl 3slabs; do
    $P scripts/fewshot.py --dataset octa500 --task two --model ${m}__$v --method logreg --shuffles 300 || exit 1; done
done
$P scripts/summarize.py > /dev/null
echo LAYERS DONE

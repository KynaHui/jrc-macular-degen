#!/bin/bash
# OCTA-500 6 mm (plan of 2026-11-29, part 3.2): normal against any disease (task two) and AMD or CNV against normal
# (task amd). Six models and the vessel measurements, then the three depth layers alone and joined.
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
D=octa500_6m
$P scripts/index_octa500.py --field 6mm || exit 1
M="dinov3_l_lvd dinov3_l_sat dinov2_l effb5_in1k biomedclip retfound_dinov2"
for m in $M; do $P scripts/extract_features.py --dataset $D --model $m || exit 1; done
for t in two amd; do for m in $M vessel; do for me in logreg ncm; do
  $P scripts/fewshot.py --dataset $D --task $t --model $m --method $me --shuffles 300 || exit 1; done; done; done
L="dinov3_l_sat dinov3_l_lvd dinov2_l biomedclip"
for m in $L; do
  for lay in full ilm opl; do $P scripts/extract_features.py --dataset ${D}_$lay --model $m || exit 1; done
  $P scripts/join_slabs.py --model $m --dataset $D || exit 1
  for t in two amd; do for v in full ilm opl 3slabs; do
    $P scripts/fewshot.py --dataset $D --task $t --model ${m}__$v --method logreg --shuffles 300 || exit 1; done; done
done
$P scripts/summarize.py > /dev/null
echo OCTA500_6MM DONE

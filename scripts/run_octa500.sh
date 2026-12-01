#!/bin/bash
# OCTA-500 3 mm: normal against disease. DINO features (best on DRAC), EfficientNet-B5, BiomedCLIP, RETFound-DINOv2,
# and the four vessel measurements. Two-class task only.
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
$P scripts/index_octa500.py || exit 1
M="dinov3_l_lvd dinov3_l_sat dinov2_l effb5_in1k biomedclip retfound_dinov2"
for m in $M; do $P scripts/extract_features.py --dataset octa500 --model $m || exit 1; done
for m in $M vessel; do for me in logreg ncm; do
  $P scripts/fewshot.py --dataset octa500 --task two --model $m --method $me --shuffles 300 || exit 1; done; done
$P scripts/summarize.py
echo OCTA500 DONE

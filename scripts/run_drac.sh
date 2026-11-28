#!/bin/bash
# Features and few-label tests for DRAC (OCTA). MIRAGE is for OCT B-scans and is not used here.
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
for m in dinov3_l_lvd dinov3_l_sat dinov2_l effb5_in1k biomedclip; do $P scripts/extract_features.py --dataset drac --model $m || exit 1; done
for m in dinov3_l_lvd dinov3_l_sat dinov2_l effb5_in1k biomedclip; do for t in two three; do for me in logreg ncm; do
  $P scripts/fewshot.py --dataset drac --task $t --model $m --method $me || exit 1; done; done; done
$P scripts/summarize.py
echo DRAC DONE

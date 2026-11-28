#!/bin/bash
# Index, features and few-label tests for MARIO task 1 (OCT pairs).
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
$P scripts/index_mario.py || exit 1
for m in dinov3_l_lvd dinov3_l_sat dinov2_l mirage_l effb5_in1k biomedclip; do $P scripts/extract_features.py --dataset mario --model $m || exit 1; done
for m in dinov3_l_lvd dinov3_l_sat dinov2_l mirage_l effb5_in1k biomedclip; do for t in two three; do for me in logreg ncm; do
  $P scripts/fewshot.py --dataset mario --task $t --model $m --method $me || exit 1; done; done; done
$P scripts/summarize.py
echo MARIO DONE

#!/bin/bash
# CPU part of stage 2 (runs next to run_queue.py): self-training, and the local change features.
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
J="--jobs 6"
for m in dinov3_l_sat dinov2_l dinov3_l_lvd effb5_in1k biomedclip; do for t in two three; do
  $P scripts/fewshot.py --dataset drac --task $t --model $m --method self $J || exit 1; done; done
for m in mirage_l dinov3_l_lvd; do
  until [ -f features/mario/${m}__localdiff.json ]; do sleep 60; done
  for t in two three; do for me in logreg ncm; do
    $P scripts/fewshot.py --dataset mario --task $t --model ${m}+ld --method $me $J || exit 1; done; done; done
for m in mirage_l biomedclip dinov3_l_lvd; do for t in two three; do
  $P scripts/fewshot.py --dataset mario --task $t --model $m --method self $J || exit 1; done; done
$P scripts/summarize.py
echo CPU DONE

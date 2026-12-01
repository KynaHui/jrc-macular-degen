#!/bin/bash
# Procedure for a small labeled set, tested on MARIO two-class (plan of 2026-11-29, part 2).
#   run_small_set.sh r1   LoRA with 50 / 100 fixed steps, no validation set; stage 2 draws (k 12 and 25, seeds 0-4)
#   run_small_set.sh r2   simulation of lab-size sets with cross-validation by patient, logistic regression (CPU)
#   run_small_set.sh r3   the same simulation with LoRA, first 5 draws per size (GPU)
cd /home/hoilam/eye/macular-degen-classfication
P="conda run --no-capture-output -n amd python -I"
case "$1" in
  r1)
    for k in 25 12; do for s in 0 1 2 3 4; do
      $P scripts/train_pair.py --arch lora_mirage --k $k --seed $s --fixed-steps 50,100 || exit 1; done; done ;;
  r2)
    for k in 12 25; do
      $P scripts/small_set.py sim --method logreg --k $k --draws 200 || exit 1
      $P scripts/small_set.py sim --method logreg --k $k --draws 200 --shuffle || exit 1; done ;;
  r3)
    for k in 12 25; do
      $P scripts/small_set.py sim --method lora --k $k --draws 5 || exit 1; done ;;
  *) echo "usage: $0 r1|r2|r3"; exit 2 ;;
esac
$P scripts/summarize.py > /dev/null
echo "$1 DONE"

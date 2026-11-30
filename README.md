# AMD anti-VEGF response: model choice on public data

Few-label tests of pretrained models on public OCT pairs (MARIO task 1) and OCTA (DRAC 2022), and trained networks on MARIO. Results and choices are in `report.md`; all tables in `experiment_log.md`. Background and plan: `../amd-antivegf-response-plan.md`.

## Setup

```bash
conda env create -f environment.yml          # environment "amd"; exact versions in requirements.lock.txt
git clone https://github.com/j-morano/MIRAGE.git third_party/MIRAGE
git -C third_party/MIRAGE checkout 35ad1c52d8e30cf76dc6fba6ee2e034453b236d3
git clone https://github.com/rmaphoh/RETFound.git third_party/RETFound   # reference only; commit 42bae98869ec3b0691898670508230e985222b4d
bash scripts/get_data.sh                     # MARIO and DRAC from Zenodo into ../data/, with md5 check
```

RETFound (stage 3) needs a Hugging Face login with access to the `YukunZhou/RETFound_*` models.

OCTA-500 disease labels: `Text labels.xlsx` inside `OCTA_3mm_part3.zip` from IEEE DataPort (free account). The zip is password-protected; the password comes from the dataset authors and is not stored in this repository. Only the spreadsheet is needed: `7z e -p<password> -o../data/OCTA500_labels/text_labels OCTA_3mm_part3.zip "OCTA_3mm/Text labels.xlsx"`. It covers the 200 eyes of the 3 mm field. The 6 mm labels are in `OCTA_6mm_part8.zip` (also password-protected): extract `OCTA_6mm/Text labels.xlsx` into `../data/OCTA500_labels/text_labels_6mm/` and `OCTA_6mm/Projection Maps/*` into `../data/OCTA500_labels/unpacked_6mm/` (`7z x`).

## Runs

| Script | Content |
|---|---|
| `scripts/run_drac.sh`, `scripts/run_mario.sh` | Stage 1: index, fixed features, few-label tests, summary |
| `scripts/run_queue.py`, `scripts/run_stage2_cpu.sh` | Stage 2: local change features, LoRA, lab network; self-training |
| `scripts/run_stage3_retfound.sh` | Stage 3: RETFound features and few-label tests |
| `scripts/vessel_measures.py` | Stage 3: vessel measurements on OCTA-500 (run with `../vessel_segmentation/.venv/bin/python -I`) |
| `scripts/run_octa500.sh` | Stage 3: OCTA-500 3 mm, normal against disease (index, features, few-label tests with 300 label shuffles as control) |
| `scripts/run_octa500_layers.sh` | OCTA-500 3 mm: the three depth layers alone and joined (`scripts/join_slabs.py`) |
| `scripts/run_octa500_6mm.sh` | OCTA-500 6 mm: normal against disease and AMD or CNV against normal; single images and the three layers joined (`index_octa500.py --field 6mm`) |
| `scripts/run_small_set.sh r1\|r2\|r3` | Procedure for a small labeled set on MARIO: LoRA with fixed steps; simulated small sets with cross-validation by patient (`scripts/small_set.py`, which also has the `eval` mode for the lab data) |
| `scripts/summarize.py` | Rebuilds `results/summary.csv`, `figures/` and `experiment_log.md` from the result files |

Not in git: `features/` (rebuilt by `extract_features.py`, 1.7 GB), `third_party/`, model weights, and the invalid MIRAGE results of stage 1 (`results/invalid_*`, kept on disk).

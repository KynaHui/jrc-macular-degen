# Stage 1 report: pretrained models with few labels, on public OCT pairs (MARIO) and OCTA (DRAC 2022)

Date: 2026-11-27. Plan: `/home/hoilam/.claude/plans/abundant-frolicking-diffie-of-427d6842-fb6a-48a2-af3e-c93ef1773706.md` (stage 1). Background: `/home/hoilam/eye/amd-antivegf-response-plan.md`.

All numbers come from `results/summary.csv`, which `scripts/summarize.py` builds from the result files. The full tables, with every k and both methods, are in `experiment_log.md`.

## 1. Summary

1. **OCT pairs (MARIO), the task closest to the lab task.** MIRAGE-Large is the best model at every number of labels. With 25 labeled pairs per class, mean test AUC is 0.822 (two classes) and 0.803 (three classes). With all 13,201 labeled pool pairs it is 0.936 and 0.918.
2. **With 25 pairs per class, MIRAGE and BiomedCLIP are not clearly different** by the plan's rule (difference 0.037; half the 95% range of the draws is 0.046). With 100 pairs per class and with all labels, MIRAGE is clearly better (0.879 against 0.812, and 0.936 against 0.844, two classes).
3. **My recommendation for OCT: MIRAGE-Large.** The plan's rule, read literally, falls back to DINOv3 when the top models tie. That fallback assumed DINOv3 would be among the top models. On MARIO, DINOv3 is far behind (0.698 at k = 25), so I do not apply it here.
4. **OCTA (DRAC 2022).** DINOv3 with satellite weights (0.899 / 0.861 at k = 25), DINOv2 (0.904 / 0.851) and DINOv3 with natural-image weights (0.885 / 0.839) are not clearly different. By the plan's rule the choice is DINOv3 with natural-image weights. The satellite weights are numerically highest.
5. **How many labels the pair task needs.** On MARIO two-class, MIRAGE reaches 0.731 with 5 pairs per class, 0.822 with 25, 0.879 with 100, and 0.936 with all labels. So 50 labeled pairs (k = 25) give about 88% of the all-label AUC on this public task.
6. **Controls.** Every run with shuffled labels gives a mean AUC between 0.482 and 0.528. So the pipeline does not leak label information.
7. **Two errors were found and fixed during the run.** Section 6 describes them. The first MIRAGE numbers came from a model whose weights were not loaded.

## 2. What was run

| Item | MARIO task 1 (OCT) | DRAC 2022 grading (OCTA) |
|---|---|---|
| Data | Zenodo record 15270469, md5 checked. 29,847 B-scan pairs, 136 patients, Heidelberg Spectralis. Each case: two B-scans of one eye from consecutive visits. | Zenodo record 10280358, md5 checked. 611 labeled wide-field OCTA images. |
| Labels | 0 reduced (4,280), 1 stable (20,141), 2 worsened (3,114), 3 other (2,312, left out). Counts equal Table 4 of the challenge paper. | 0 no retinopathy (329), 1 non-proliferative (212), 2 proliferative (70). |
| Tasks | `three`: reduced / stable / worsened. `two`: reduced against stable or worsened. The two-class task is provisional until "responder" is defined by Dr. Ali. | `three`: the grade. `two`: no retinopathy against any. |
| Split | Official groups: pool 68 patients (13,201 labeled pairs), validation 34, test 34 (7,839 pairs). No patient is in two groups (checked in the code). | Only the training images have public labels. Random split per grade, seed 0: pool 305, validation 122, test 184. No patient number exists, so the split is by image. |
| Classifier input | Before features, after features and their difference, standardized with the pool images, then scaled to length 1. | The image features, same scaling. |

Models (weights fixed): DINOv3 ViT-L with natural-image weights, DINOv3 ViT-L with satellite weights, DINOv2 ViT-L, EfficientNet-B5 (ImageNet), BiomedCLIP, MIRAGE-Large (MARIO only; it was trained on OCT B-scans).

Methods: logistic regression (C chosen on the validation patients for each k) and nearest class mean. k labeled cases per class are drawn from the pool, at most one per scan pair when possible. Each k is repeated on 100 draws. The tables show the mean test AUC; the plots also show the range that contains 95% of the draws.

## 3. Results on MARIO (OCT pairs)

Mean test AUC, logistic regression. k = labeled pairs per class.

**Two classes (reduced against stable or worsened)**

| Model | k = 5 | k = 25 | k = 100 | All labels | Shuffled labels |
|---|---|---|---|---|---|
| MIRAGE-Large | 0.731 | 0.822 | 0.879 | 0.936 | 0.508 |
| BiomedCLIP | 0.702 | 0.779 | 0.812 | 0.844 | 0.495 |
| EfficientNet-B5 (ImageNet) | 0.605 | 0.712 | 0.780 | 0.852 | 0.482 |
| DINOv3 ViT-L (natural images) | 0.589 | 0.698 | 0.789 | 0.883 | 0.486 |
| DINOv2 ViT-L | 0.593 | 0.693 | 0.781 | 0.892 | 0.492 |
| DINOv3 ViT-L (satellite images) | 0.538 | 0.612 | 0.704 | 0.836 | 0.485 |

**Three classes (reduced / stable / worsened), macro one-against-rest AUC**

| Model | k = 5 | k = 25 | k = 100 | All labels | Shuffled labels |
|---|---|---|---|---|---|
| MIRAGE-Large | 0.716 | 0.803 | 0.866 | 0.918 | 0.499 |
| BiomedCLIP | 0.684 | 0.774 | 0.802 | 0.832 | 0.495 |
| EfficientNet-B5 (ImageNet) | 0.601 | 0.705 | 0.769 | 0.838 | 0.489 |
| DINOv3 ViT-L (natural images) | 0.584 | 0.689 | 0.780 | 0.873 | 0.495 |
| DINOv2 ViT-L | 0.579 | 0.685 | 0.781 | 0.879 | 0.497 |
| DINOv3 ViT-L (satellite images) | 0.525 | 0.594 | 0.693 | 0.816 | 0.496 |

Plots: `figures/mario_two_auc_vs_k.png`, `figures/mario_three_auc_vs_k.png`.

Observations:

- The OCT pair task needs more labels than the OCTA grading task. With 5 pairs per class most models are below 0.61.
- The order of the general models changes with the number of labels. BiomedCLIP (512 features) is second with few labels but last but one with all labels. DINOv2 and DINOv3 are weak with few labels and strong with all labels.
- The model trained on OCT (MIRAGE) is best at every k. On this task, pretraining on the same image type matters more than model size or general training data.
- Comparison with the challenge: with all labels, MIRAGE reaches macro-F1 0.685 on three classes. The challenge finalists reached 0.69 to 0.859 on four classes with fully trained networks. The numbers are not directly comparable (different classes, fixed features), but they are in the same range.

## 4. Results on DRAC 2022 (OCTA)

Mean test AUC, logistic regression. k = labeled images per class. The proliferative class has 35 pool images, so the three-class task stops at k = 25.

| Model | Two classes, k = 5 | Two classes, k = 25 | Two classes, all | Three classes, k = 5 | Three classes, k = 25 | Three classes, all |
|---|---|---|---|---|---|---|
| DINOv3 ViT-L (satellite images) | 0.809 | 0.899 | 0.934 | 0.772 | 0.861 | 0.908 |
| DINOv2 ViT-L | 0.863 | 0.904 | 0.930 | 0.794 | 0.851 | 0.899 |
| DINOv3 ViT-L (natural images) | 0.821 | 0.885 | 0.930 | 0.774 | 0.839 | 0.897 |
| EfficientNet-B5 (ImageNet) | 0.725 | 0.824 | 0.895 | 0.704 | 0.809 | 0.862 |
| BiomedCLIP | 0.744 | 0.834 | 0.885 | 0.705 | 0.766 | 0.820 |

Shuffled-label controls: 0.489 to 0.528. Plots: `figures/drac_two_auc_vs_k.png`, `figures/drac_three_auc_vs_k.png`.

Observations:

- On OCTA the large self-supervised models (DINOv2, DINOv3) are best, and the three are close. This agrees with Budimir et al. 2026: satellite weights help on en-face vessel images.
- The satellite weights are the worst DINO model on OCT B-scans (section 3) but the best on OCTA. So the best model depends on the image type, and the choice must be made separately for OCT and OCTA.

## 5. Model choice

| Image type | Rule result (k = 25, mean of both tasks) | My recommendation |
|---|---|---|
| OCT B-scan pairs | MIRAGE 0.813, BiomedCLIP 0.776: not clearly different at k = 25. | **MIRAGE-Large.** Highest at every k, and clearly highest at k = 100 and with all labels. License CC BY-NC 4.0 (research use). |
| OCTA en-face | DINOv3 satellite 0.880, DINOv2 0.878, DINOv3 natural 0.862: not clearly different. The rule's fallback is DINOv3 with natural-image weights. | **DINOv3 ViT-L**, natural or satellite weights. Keep both until the lab OCTA data can decide. |

## 6. Errors found during the run

1. **MIRAGE weights were not loaded.** The Hugging Face loader of MIRAGE (`MIRAGEhf.from_pretrained`) passed the weight file to `MIRAGEWrapper.load_state_dict`. That method gives the file's keys, which start with `model.`, to the inner model, and the loader is not strict. So no weight was loaded and no error appeared. Only 2 of 295 tensors matched the file. The first MIRAGE results (AUC about 0.53) came from a random network. Fix: `scripts/extract_features.py` now loads the file directly with a strict check. The invalid files are kept in `results/invalid_mirage_fp16/` and `results/invalid_mirage_not_loaded/`. Anyone else in the lab who uses MIRAGE from Hugging Face should check this.
2. **The first shuffled-label control used one shuffle** and gave 0.607 on one DRAC run. One shuffle is too noisy. The control now uses 10 shuffles; all DRAC logistic-regression runs were repeated with it.

Half precision was also checked: all six models give the same features in half and full precision (cosine 1.000), once the MIRAGE weights are loaded. MIRAGE still runs in full precision.

## 7. Limits

- MARIO labels describe the change of disease activity on OCT between two visits. The lab labels describe the response to injections. They are related, not the same.
- The lab task uses OCTA pairs. No public OCTA dataset with pairs exists, so the OCT result and the OCTA result come from different tasks. Which model works best on lab OCTA pairs is still open.
- DRAC is split by image, not by patient, because the label file has no patient number. Two images of one person can be in pool and test. DRAC numbers may therefore be slightly too high.
- On MARIO, a draw takes at most one B-scan per scan pair. B-scans of one eye from other visit pairs can still be in the same draw.
- Each result uses one test set per dataset. The 95% ranges show the variation between draws of the training labels, not the uncertainty of the test set.
- The models are used with fixed weights and a linear classifier. Fine-tuning (stage 2) can change the order.

## 8. Files

| Path | Content |
|---|---|
| `scripts/get_data.sh`, `finish_mario.sh` | Download, md5 check and unpacking |
| `scripts/index_mario.py`, `index_drac.py` | Case lists and splits (`index/`) |
| `scripts/extract_features.py` | Fixed features per model (`features/`) |
| `scripts/fewshot.py` | Few-label tests (`results/fewshot/`, one row per draw) |
| `scripts/summarize.py` | `results/summary.csv`, `figures/`, `experiment_log.md` |
| `scripts/run_drac.sh`, `run_mario.sh` | The full runs, in order |
| `environment.yml`, `requirements.lock.txt` | Conda environment `amd` and exact versions |

## 9. Stage 2: self-training, local change features and trained networks (run 2026-11-27 to 2026-11-28)

### 9.1 Summary

1. **LoRA fine-tuning of MIRAGE is the best method at every number of labels** on MARIO two-class: 0.849 (k = 12), 0.863 (k = 25), 0.898 (k = 100), 0.961 (all labels). On each of the 15 draws where both used the same labeled cases (seeds 0 to 4), it is higher than logistic regression on fixed MIRAGE features, by 0.01 to 0.06.
2. **The lab's 2026 network (two EfficientNet-B5) needs many labels.** With all labels it reaches 0.936, equal to fixed MIRAGE features. With 25 pairs per class it is near chance from a random start (0.542) and 0.743 from ImageNet weights.
3. **Self-training does not help.** It is equal or lower than plain logistic regression on MARIO (MIRAGE k = 100: 0.852 against 0.879) and within 0.011 on DRAC.
4. **The local change feature does not help.** Adding the mean absolute difference of the patch tokens changes the AUC by 0.009 or less at every k, for MIRAGE and DINOv3.
5. **Recommendation for the lab's 50 images (OCT):** MIRAGE-Large with LoRA, the pair input [before, after, after − before], and a linear head.

### 9.2 What was run

| Item | Setting |
|---|---|
| Self-training | Logistic regression with the C of stage 1 for each k. Unlabeled pool cases with predicted probability ≥ 0.9 get that label; fit again; three rounds. Same 100 test draws as stage 1. DRAC: 5 models. MARIO: MIRAGE, BiomedCLIP, DINOv3 natural. |
| Local change feature | Both B-scans encoded with fixed weights; mean over positions of \|token after − token before\| (1,024 numbers), added to the stage 1 input. MIRAGE and DINOv3 natural, both MARIO tasks, logistic regression and nearest class mean. |
| LoRA (`scripts/train_pair.py --arch lora_mirage`) | MIRAGE-Large, one encoder for both scans, LoRA rank 8 on qkv and proj of all 24 blocks (1.2 M trainable numbers). Head: LayerNorm and linear on [before, after, after − before]. AdamW, 1e-4 for LoRA, 1e-3 for the head, batch 16. Few labels: 300 steps; all labels: 3 epochs. |
| Lab network (`--arch lab_scratch`, `lab_imnet`) | Two EfficientNet-B5 with separate weights, feature maps joined, 1 × 1 convolution to 512 channels, ReLU, average pooling, linear. Adam 1e-4, weight decay 1e-5, batch 8, rate halved every 20 epochs, 60 epochs, input 512. Version A: random start. Version B: ImageNet weights. The time rule (12 h) was not needed: the all-label runs took 8.7 h and 8.0 h. |
| Common to the trained runs | Two-class task only. Draws from `fewshot.draw` with seeds 0 to 4 (the same cases as stage 1 draws 0 to 4). Cross-entropy with balanced class weights. Horizontal flip and rotation up to 10°, the same for both scans. The checkpoint with the best AUC on a fixed set of 1,000 validation cases is kept (not accuracy, as in the lab paper: the two-class task has about 1 reduced case to 5 others, and accuracy favours always predicting the larger class). Test on all 7,839 test pairs. |

### 9.3 Results on MARIO, two classes

Mean test AUC. Trained networks: 5 draws (one run for all labels). Fixed features: 100 draws.

| Method | k = 12 | k = 25 | k = 100 | All labels | Balanced accuracy, all labels | Macro-F1, all labels |
|---|---|---|---|---|---|---|
| MIRAGE fixed + logistic regression (stage 1) | 0.786 | 0.822 | 0.879 | 0.936 | 0.856 | 0.776 |
| MIRAGE fixed + local change + logistic regression | 0.785 | 0.823 | 0.880 | 0.937 | | |
| MIRAGE fixed + self-training | 0.764 | 0.793 | 0.852 | – | | |
| **MIRAGE + LoRA** | **0.849** | **0.863** | **0.898** | **0.961** | **0.877** | **0.874** |
| Lab network A, random start | – | 0.542 | 0.725 | 0.936 | 0.855 | 0.820 |
| Lab network B, ImageNet start | – | 0.743 | 0.856 | 0.936 | 0.858 | 0.838 |

LoRA against fixed MIRAGE features on the same draws (seeds 0 to 4):

| k | LoRA | Fixed + logistic regression |
|---|---|---|
| 12 | 0.849, 0.853, 0.867, 0.831, 0.845 | 0.823, 0.835, 0.842, 0.773, 0.832 |
| 25 | 0.855, 0.846, 0.848, 0.882, 0.882 | 0.835, 0.817, 0.827, 0.835, 0.872 |
| 100 | 0.911, 0.884, 0.886, 0.905, 0.906 | 0.888, 0.864, 0.855, 0.886, 0.895 |

Three classes (fixed features only): the local change feature gives 0.807 against 0.803 at k = 25 and 0.922 against 0.918 with all labels for MIRAGE; self-training gives 0.795 at k = 25.

### 9.4 Results on DRAC (OCTA), self-training

| Model | Two classes, k = 25: logreg / self | Three classes, k = 25: logreg / self |
|---|---|---|
| DINOv3 satellite | 0.899 / 0.895 | 0.861 / 0.850 |
| DINOv2 | 0.904 / 0.904 | 0.851 / 0.851 |
| DINOv3 natural | 0.885 / 0.884 | 0.839 / 0.830 |
| EfficientNet-B5 | 0.824 / 0.818 | 0.809 / 0.806 |
| BiomedCLIP | 0.834 / 0.837 | 0.766 / 0.766 |

### 9.5 Limits of stage 2

- The trained runs use 5 draws, so their means are less certain than the 100-draw means of the fixed features.
- The trained runs use 1,000 labeled validation cases to choose the checkpoint. With the lab's 50 images such a validation set will not exist; cross-validation or a fixed number of steps will be needed. Stage 1 also used the validation patients (to choose C).
- Only the two-class task was trained, and only on OCT. LoRA was not tried on OCTA.
- One bug was fixed during the run: the validation sampling dropped the label column in this pandas version, so the first two LoRA runs stopped at once. They were deleted and run again.

### 9.6 Files

`scripts/extract_localdiff.py`, `scripts/train_pair.py`, `scripts/run_queue.py` (GPU queue), `scripts/run_stage2_cpu.sh` (CPU jobs). Results: `results/trained/<run>/` (log, validation curve, test predictions) and `results/trained/<run>.csv`; queue log `results/trained/queue.log`. All rows are in `results/summary.csv` and `experiment_log.md`.

## 10. Stage 3 (run 2026-11-28)

### 10.1 RETFound in the stage 1 tables

Same procedure as stage 1 (fixed weights, logistic regression, 100 draws). RETFound weights from Hugging Face (`YukunZhou/RETFound_mae_natureOCT`, `RETFound_mae_natureCFP`, `RETFound_dinov2_meh`), loaded into a timm ViT-L at the native input size 224. RETFound's own loader (`main_finetune.py`) is not strict, like MIRAGE's; `scripts/extract_features.py` checks that every encoder tensor is in the file.

Mean test AUC, logistic regression:

| Dataset, task | Model | k = 5 | k = 25 | k = 100 | All labels |
|---|---|---|---|---|---|
| MARIO, two | **MIRAGE-Large** | **0.731** | **0.822** | **0.879** | **0.936** |
| MARIO, two | RETFound-MAE (OCT weights) | 0.604 | 0.711 | 0.807 | 0.908 |
| MARIO, three | **MIRAGE-Large** | **0.716** | **0.803** | **0.866** | **0.918** |
| MARIO, three | RETFound-MAE (OCT weights) | 0.589 | 0.701 | 0.797 | 0.893 |
| DRAC, two | DINOv2 / DINOv3 satellite (stage 1) | 0.863 / 0.809 | 0.904 / 0.899 | 0.924 / 0.930 | 0.930 / 0.934 |
| DRAC, two | RETFound-DINOv2 (color photo weights) | 0.728 | 0.835 | 0.897 | 0.910 |
| DRAC, two | RETFound-MAE (color photo weights) | 0.719 | 0.814 | 0.858 | 0.865 |
| DRAC, three | RETFound-DINOv2 | 0.704 | 0.781 | – | 0.827 |
| DRAC, three | RETFound-MAE (color photo) | 0.684 | 0.765 | – | 0.816 |

- **RETFound does not change the model choice.** On OCT pairs RETFound-OCT is second to MIRAGE with all labels, but with few labels it is close to the general models (0.711 at k = 25, against 0.822 for MIRAGE). On OCTA both RETFound versions are below DINOv2 and DINOv3.
- RETFound was used at 224 pixels, its training size; the other ViTs used 512 or 518. Part of the gap may come from the smaller input.
- Shuffled-label controls: 0.484 to 0.513, except RETFound-MAE color photo on DRAC two-class (0.552, mean of 10 shuffles on 184 test images). This is the highest control of all runs; it is still far below the real result (0.865).

### 10.2 Vessel measurements on OCTA-500

`scripts/vessel_measures.py` (runs with `../vessel_segmentation/.venv`). Vessel map from the retrained network `cf_octa` of the vessel segmentation project, at its chosen working size, threshold 0.5. All 500 OCTA-500 en-face images (200 of 3 mm, 300 of 6 mm). Results per image in `results/vessel/octa500_measures.csv`, vessel maps in `results/vessel/maps/`.

| Measure | 3 mm, mean (SD) | 6 mm, mean (SD) |
|---|---|---|
| Vessel area (fraction of the image) | 0.083 (0.006) | 0.090 (0.009) |
| Vessel length (mm) | 30.1 (2.1) | 81.2 (7.2) |
| Length density (mm per mm²) | 3.34 (0.24) | 2.26 (0.20) |
| Fractal dimension | 1.416 (0.019) | 1.456 (0.025) |
| Dice against the large-vessel labels | 0.829 | 0.864 |

- **The maps show large vessels, not capillaries.** The network was trained on large-vessel labels. The labels in `vessel_segmentation/data/OCTA500_*/labels/` cover 37 to 42% of the image and are a different label type; the maps are not compared with them.
- **Orientation found during the check.** The images in `vessel_segmentation/data/OCTA500_*` are the OCTA-FRNet images of the vessel project, turned by 90° (3 mm) or 270° (6 mm) (pixel correlation 0.995 to 1.0 after the turn). Without the turn the Dice is 0.08 to 0.10. The measurements do not depend on the orientation. Anyone who combines the two copies must turn one of them.
- The 3 mm maps have 28% more vessel area than the labels (6 mm: 2% less). Compare vessel area only between images measured with the same network and the same field size.
- These numbers are a reference for the lab data. A comparison of normal and disease eyes needs the OCTA-500 disease labels (next step).

### 10.3 OCTA-500 3 mm: normal against disease (run 2026-11-29)

**Data.** `Text labels.xlsx` from `OCTA_3mm_part3.zip` (IEEE DataPort). It covers the 200 eyes of the 3 mm field (IDs 10301 to 10500): 160 normal, 29 DR (diabetic retinopathy), 6 AMD, 5 CNV. The 6 mm labels are used in 10.5. Images: the 3 mm en-face images of the vessel project. Task: normal (0) against any disease (1). One eye per ID and no patient number, so the split is by eye: per class, seed 0, 100 pool, 40 validation, 60 test eyes. The pool has 20 diseased eyes, so the largest k is 12. The test set has 12 diseased eyes, so the ranges are wide.

**Method.** As in stage 1: fixed weights, logistic regression, 100 draws per k. The control uses 300 label shuffles (`fewshot.py --shuffles 300`). With 10 shuffles, as for the other datasets, the controls were 0.51 to 0.61: one shuffle has a standard deviation of 0.12 to 0.21 AUC on this test set, so a mean of 10 is too noisy.

Mean test AUC, logistic regression (`scripts/run_octa500.sh`):

| Features | k = 5 | k = 12 | All labels | Control (300 shuffles) |
|---|---|---|---|---|
| DINOv3 ViT-L (satellite images) | 0.876 | **0.912** | 0.922 | 0.505 |
| BiomedCLIP | 0.848 | 0.884 | 0.911 | 0.498 |
| DINOv3 ViT-L (natural images) | 0.798 | 0.867 | **0.944** | 0.496 |
| RETFound-DINOv2 (color photo weights) | 0.833 | 0.849 | 0.859 | 0.507 |
| DINOv2 ViT-L | 0.801 | 0.848 | 0.899 | 0.502 |
| EfficientNet-B5 (ImageNet) | 0.714 | 0.762 | 0.826 | 0.504 |
| Vessel measurements (4 numbers) | 0.579 | 0.644 | 0.670 | 0.489 |

Plot: `figures/octa500_two_auc_vs_k.png`. Ranges over the draws are in `experiment_log.md`.

- **The model order agrees with DRAC only roughly.** DINOv3 with satellite weights is again among the best. BiomedCLIP is second here and fourth on DRAC. DINOv2 is fifth here and first on DRAC at k = 25. The 95% ranges at k = 12 overlap for the top five models (for example 0.86 to 0.95 for DINOv3 satellite and 0.79 to 0.89 for DINOv2).
- **The four vessel measurements alone separate normal from disease weakly** (0.67 with all labels). The image features from the pretrained models are much better on this task.
- Most diseased eyes here are DR (29 of 40). Only 11 are AMD or CNV, too few for a separate AMD test. The 6 mm field has more AMD and CNV eyes.

### 10.4 OCTA-500 3 mm: depth layers alone and joined (run 2026-11-29)

**Question.** The lab's device gives several top-view images (layers) per OCTA scan. The research plan says: encode each layer separately and join the feature vectors. This had not been tested.

**Data.** The release has three OCTA projection maps per eye: full retina, inner retina (ILM to OPL) and outer retina (OPL to BM). In wet AMD, the new vessels (CNV) appear in the outer layer, which has no vessels in a healthy eye. The images used in section 10.3 are the inner-retina maps (pixel correlation 1.000 on 20 eyes, after a 90° turn; 0.81 with the full map, 0.73 with the outer map). Same eyes, split and task as in 10.3. "Joined" = the three feature vectors side by side. `scripts/run_octa500_layers.sh`.

Mean test AUC, logistic regression, k = 12 (in brackets: all labels):

| Model | Full | Inner (10.3) | Outer | Three joined |
|---|---|---|---|---|
| DINOv3 ViT-L (satellite images) | 0.849 (0.906) | 0.912 (0.922) | 0.895 (0.939) | 0.917 (0.972) |
| DINOv3 ViT-L (natural images) | 0.817 (0.882) | 0.867 (0.944) | 0.861 (0.922) | 0.893 (0.944) |
| DINOv2 ViT-L | 0.797 (0.842) | 0.848 (0.899) | 0.814 (0.880) | 0.864 (0.931) |
| BiomedCLIP | 0.787 (0.804) | 0.884 (0.911) | 0.855 (0.892) | 0.890 (0.911) |

Controls (300 shuffles): 0.491 to 0.505.

- **Rule fixed in the plan:** the joined layers count as better only if they beat the best single layer at k = 12 by more than half the 95% range of the draws. For all four models the difference is +0.005 to +0.025 and half the range is 0.058 to 0.093. So: **no clear difference** on this set.
- The joined layers are numerically equal or higher for every model, at k = 12 and with all labels. The full-retina map alone is the weakest layer for every model.
- With 12 diseased test eyes, mostly DR, this test is weak. The 6 mm eyes (more AMD and CNV) are the better test of the outer layer.
- For the lab data: keep encoding each layer separately and joining them. It is never worse here, and it costs only more features.

### 10.5 OCTA-500 6 mm: normal against disease, and AMD or CNV against normal (run 2026-11-29)

**Data.** `Text labels.xlsx` from `OCTA_6mm_part8.zip` (IEEE DataPort), 300 eyes (IDs 10001 to 10300): 91 normal, 43 AMD, 11 CNV, 35 DR, 14 CSC, 10 RVO, 96 other. Images: the three OCTA projection maps of the release (full, inner, outer retina). The single-image rows use the inner-retina map, the same layer as in 10.3. Split by eye within each disease class, seed 0: 152 pool, 60 validation, 88 test eyes. Two tasks:

- `two`: normal (0) against any disease (1). Test set: 27 normal, 61 diseased.
- `amd`: normal (0) against AMD or CNV (1); eyes with other diseases are left out. Test set: 27 normal, 15 AMD or CNV. The pool has 28 AMD or CNV eyes, so k = 25 is possible.

Method as in 10.3 (logistic regression, 100 draws, 300 label shuffles). `scripts/run_octa500_6mm.sh`. Controls: 0.492 to 0.508 for all 44 logistic-regression runs.

Mean test AUC, logistic regression, single image (inner retina):

| Features | two, k = 12 | two, k = 25 | two, all | amd, k = 12 | amd, k = 25 | amd, all |
|---|---|---|---|---|---|---|
| BiomedCLIP | 0.670 | 0.746 | **0.811** | 0.723 | 0.764 | 0.777 |
| EfficientNet-B5 (ImageNet) | **0.697** | **0.751** | 0.803 | **0.741** | **0.784** | **0.839** |
| DINOv3 ViT-L (satellite images) | 0.680 | 0.740 | 0.771 | 0.641 | 0.715 | 0.760 |
| DINOv3 ViT-L (natural images) | 0.680 | 0.736 | 0.789 | 0.636 | 0.694 | 0.706 |
| DINOv2 ViT-L | 0.627 | 0.706 | 0.775 | 0.626 | 0.735 | 0.792 |
| RETFound-DINOv2 | 0.662 | 0.696 | 0.686 | 0.642 | 0.685 | 0.711 |
| Vessel measurements (4 numbers) | 0.506 | 0.512 | 0.562 | 0.631 | 0.699 | 0.713 |

Mean test AUC by layer, logistic regression, task `amd` (in brackets: task `two`), k = 25:

| Model | Full | Inner | Outer | Three joined |
|---|---|---|---|---|
| DINOv2 ViT-L | 0.847 (0.770) | 0.735 (0.706) | 0.786 (0.744) | **0.856** (**0.805**) |
| BiomedCLIP | 0.849 (0.747) | 0.764 (0.746) | 0.814 (0.695) | 0.843 (0.778) |
| DINOv3 ViT-L (natural images) | 0.799 (0.782) | 0.694 (0.736) | 0.814 (0.744) | 0.844 (0.785) |
| DINOv3 ViT-L (satellite images) | 0.713 (0.758) | 0.715 (0.740) | 0.766 (0.761) | 0.772 (0.782) |

Plots: `figures/octa500_6m_two_auc_vs_k.png`, `figures/octa500_6m_amd_auc_vs_k.png`.

- **The 6 mm tasks are harder than the 3 mm task.** The best single-image AUC with all labels is 0.81 (two) and 0.84 (amd), against 0.94 on 3 mm. The `two` task includes 96 "other" eyes with many different diseases.
- **The inner-retina map alone is a poor choice here.** It is the weakest or second-weakest layer for every model on task `amd`. This is expected: CNV lies below the inner retina.
- **Joining the three layers works.** By the rule fixed in the plan (joined better than the best single layer at k = 12 by more than half the 95% range), there is no clear difference from the best single layer: the difference at k = 12 is −0.018 to +0.019, and half the range is 0.09 to 0.15. But which single layer is best changes with the model and the task, and at k = 12 and 25 the joined features are always within 0.02 of the best one (with all labels, once 0.06 below: DINOv3 satellite on `two`). Against the inner layer alone, joining adds 0.06 to 0.15 AUC at k = 25 on task `amd`.
- **Model order.** With single inner-retina images, EfficientNet-B5 and BiomedCLIP are best and the DINO models lower. With the three layers joined, DINOv2, DINOv3 (natural) and BiomedCLIP are close (0.84 to 0.86 at k = 25 on `amd`) and the DINOv3 satellite weights are lowest (0.77). The 95% ranges overlap.
- The four vessel measurements are near chance for `two` (0.56) and weak for `amd` (0.71).

### 10.6 OCTA model choice over all OCTA tasks

| Task | Best (k = 25 or largest k) | Close to it |
|---|---|---|
| DRAC, diabetic retinopathy grade (single image, wide field) | DINOv2 0.904 | DINOv3 satellite 0.899, DINOv3 natural 0.885 |
| OCTA-500 3 mm, normal against disease (k = 12), three layers joined | DINOv3 satellite 0.917 | DINOv3 natural 0.893, BiomedCLIP 0.890 |
| OCTA-500 6 mm, normal against disease, three layers joined | DINOv2 0.805 | DINOv3 natural 0.785, DINOv3 satellite 0.782 |
| OCTA-500 6 mm, AMD or CNV against normal, three layers joined | DINOv2 0.856 | DINOv3 natural 0.844, BiomedCLIP 0.843 |

- No model is best on every task, and the ranges overlap.
- **DINOv2 ViT-L** is the best or within 0.02 of the best on three of the four tasks, including AMD or CNV against normal. On 3 mm it is 0.05 below the best. DINOv3 with natural-image weights is within 0.03 of the best on all four. The satellite weights are best on 3 mm but lowest on the AMD task.
- For the lab's OCTA: **DINOv2 ViT-L with the layers encoded separately and joined**, fixed in advance; DINOv3 (natural images) as the second model. The layer choice matters more than the model choice on the AMD task.

## 11. Procedure for a small labeled set (run 2026-11-29)

### 11.1 Why

The lab set has about 50 images. It cannot give a validation set. Stages 1 and 2 used 1,000 or more labeled validation cases to choose settings: the strength C of the logistic regression and the LoRA checkpoint. So for the lab data every setting must be fixed in advance, and the score must come from cross-validation by patient. This section fixes the settings and measures the procedure on MARIO two-class, at the lab's size.

### 11.2 Settings, fixed before the runs

| Setting | Value | Reason (saved validation results of stages 1 and 2) |
|---|---|---|
| Logistic regression strength C | 10 | Chosen at every k from 12 to 100 for MIRAGE on MARIO. From C = 1 to C = 100 the validation AUC differs by 0.01 or less at k = 12 and 25. |
| LoRA training length | 50 steps, batch 16, no checkpoint choice | Mean validation AUC of the 15 saved few-label runs, by step: highest at 25 to 50 steps for k = 25, flat for k = 12, near the highest at step 50 for k = 100. |

### 11.3 LoRA without a validation set (R1)

`train_pair.py --fixed-steps 50,100`, the same 10 draws as stage 2 (k = 12 and 25, seeds 0 to 4), tested on all 7,839 test pairs. Mean test AUC:

| k | LoRA, 50 fixed steps | LoRA, 100 fixed steps | LoRA, checkpoint chosen on validation (stage 2) | Fixed features + logistic regression (same draws) |
|---|---|---|---|---|
| 12 | 0.846 | 0.846 | 0.849 | 0.821 |
| 25 | **0.861** | 0.857 | 0.863 | 0.837 |

- Without a validation set, LoRA loses at most 0.003 AUC.
- At 50 steps LoRA is higher than logistic regression on all 10 draws (by 0.006 to 0.055).
- **Decision rule fixed in the plan:** LoRA stays the recommended method for OCT pairs if, at 50 fixed steps, its mean test AUC is higher than logistic regression at k = 12 and at k = 25. Both hold, so **LoRA stays**.

### 11.4 How close is a cross-validated score to the true score? (R2, logistic regression)

`scripts/small_set.py sim`. One draw: 15 random MARIO pool patients, then k pairs per class from them (at most one pair per eye and visit pair). On average, 11 (k = 12) or 14 (k = 25) of the 15 patients give a pair. For each draw:

- **cross-validated AUC:** each patient is left out once; logistic regression is trained on the other patients (C = 10, features standardized with the training cases of the fold) and predicts the left-out cases; the AUC is taken over all left-out predictions; 95% interval by bootstrap over patients;
- **reference AUC:** the same model trained on the whole draw and tested on the 7,839 MARIO test pairs. This is the true score of the model trained on that small set.

| | k = 12 (24 pairs) | k = 25 (50 pairs) |
|---|---|---|
| Draws | 200 | 200 |
| Mean reference AUC | 0.782 | 0.814 |
| Mean cross-validated AUC | 0.711 | 0.771 |
| Cross-validated minus reference: mean (95% of draws) | −0.071 (−0.36 to +0.14) | −0.042 (−0.18 to +0.09) |
| Mean width of the 95% interval | 0.40 | 0.26 |
| Draws whose interval contains the reference AUC | 85% | 88% |
| Draws whose interval lies above 0.5 | 53% | 93% |
| Control, shuffled labels (200 draws): mean cross-validated AUC | 0.464 | 0.478 |
| Control: draws whose interval lies above 0.5 | 6.5% | 5.0% |

- **The cross-validated score is too low on average** (by 0.07 at 24 pairs and 0.04 at 50 pairs). Two reasons: each fold trains on fewer patients than the final model, and leave-one-out with pooled predictions is known to push the AUC down (the control is 0.46 to 0.48, not 0.50).
- **A single score varies widely.** With 50 pairs, 95% of draws land within −0.18 to +0.09 of the true score. With 24 pairs the range is −0.36 to +0.14.
- **With 50 pairs, the procedure detects a real signal in 93% of draws** (interval above 0.5), and gives a false signal on shuffled labels in 5%. With 24 pairs it detects the signal in only 53% of draws.
- The intervals contain the true score in 85 to 88% of draws, not 95%. They are slightly too narrow.

### 11.5 The same with LoRA (R3)

`small_set.py sim --method lora`, the first 5 draws of 11.4 for each size (the same patients and pairs). Each fold trains LoRA for 50 steps. About 7.5 minutes per draw.

| | k = 12, LoRA | k = 12, logistic regression (same 5 draws) | k = 25, LoRA | k = 25, logistic regression (same 5 draws) |
|---|---|---|---|---|
| Mean reference AUC | **0.829** | 0.787 | **0.826** | 0.808 |
| Mean cross-validated AUC | 0.833 | 0.771 | 0.767 | 0.732 |
| Cross-validated minus reference, range over the 5 draws | −0.13 to +0.17 | | −0.14 to +0.07 | |
| Draws whose interval lies above 0.5 | 5 of 5 | | 5 of 5 | |

- **LoRA is better than logistic regression on these small sets too.** Its reference AUC is higher on 9 of the 10 draws, by up to 0.08 (the tenth: 0.810 against 0.811). This agrees with 11.3.
- The cross-validated score of LoRA varies from draw to draw as much as that of logistic regression. Five draws per size are too few to measure its bias.
- **One draw scored 1.000 with both methods** (k = 12, draw 3). Its true scores are 0.830 (LoRA) and 0.805 (logistic regression). With logistic regression, 3 of 200 draws at k = 12 reached 0.95 or more, and none with shuffled labels. So an easy small set can give a near-perfect score by chance. A perfect score on the lab data should not be trusted on its own.

### 11.6 Procedure for the lab data

1. Fix every setting before the lab data is opened: MIRAGE-Large with LoRA, 50 training steps, batch 16, input [before, after, after − before]; for comparison, fixed MIRAGE features with logistic regression, C = 10.
2. Score by leave-one-patient-out cross-validation: `small_set.py eval --method lora --cases <lab file>.csv` (columns `case_id, patient, y, img_a, img_b`). Report the AUC with its bootstrap interval over patients.
3. Read the result with the numbers of 11.4 and 11.5: on average the score is 0.04 to 0.07 below the true value, a single score can be off by 0.2 or more in either direction, and with about 25 pairs a real signal is missed in about half of the cases.
4. Add the shuffled-label test once the design of the lab data is known.

## 12. Next steps

- For the lab data: MIRAGE with LoRA, 50 fixed steps, as the first model for OCT (section 11.6); for OCTA, DINOv2 with the layers joined (section 10.6).
- The lab's answers on the task definition and the data (pairs, layers, patients) decide the rest.

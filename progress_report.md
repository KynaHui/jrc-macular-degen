# Progress report: AMD anti-VEGF response project

Date: 2026-11-29. Project with Bo Wen and Dr. Amr Ali.
Folder: `/home/hoilam/eye/macular-degen-classfication/` (git repository, not pushed).
Detailed results: `report.md`. All tables: `experiment_log.md`. Research plan: `../amd-antivegf-response-plan.md`.

## 1. The task

- **Disease.** Wet AMD (age-related macular degeneration). Abnormal vessels grow under the retina and leak fluid.
- **Treatment.** Anti-VEGF injections into the eye. Some eyes respond, some do not.
- **Goal.** Classify the response (responder or not) from the pair of images before and after the injections, on OCT and OCTA.
- **Constraint.** The lab data is small (about 50 images) and has not arrived. So the work so far uses public data, to choose the pretrained model and the training method.

## 2. What was done

| Step | Date | Content |
|---|---|---|
| Background | 2026-11-27 | Read the lab's earlier work (Bo, Dr. Ali, Morsy et al. 2026), and papers on other eye diseases and general computer vision. Wrote the research plan. |
| Setup | 2026-11-27 | New conda environment `amd`. Downloaded MARIO (OCT pairs) and DRAC 2022 (OCTA) from Zenodo; every file checked against its md5. |
| Stage 1 | 2026-11-27 | Six pretrained models with fixed weights; few-label tests with 1 to 100 labeled cases per class, 100 random draws each. |
| Stage 2 | 2026-11-27 to 28 | Self-training, a local change feature, LoRA fine-tuning of MIRAGE, and a rebuild of the lab's 2026 network (two EfficientNet-B5). About 20 GPU hours. |
| Stage 3 | 2026-11-28 | RETFound (after Hugging Face access) and vessel measurements on OCTA-500. |
| Git | 2026-11-28 | Repository in the project folder. |
| OCTA-500 | 2026-11-29 | Disease labels of the 3 mm and 6 mm eyes; normal against disease, AMD or CNV against normal, depth layers. |
| Small-set procedure | 2026-11-29 | LoRA without a validation set; cross-validation by patient tested on MARIO at the lab's size. |

## 3. Data

| Dataset | Image type | Size | Use |
|---|---|---|---|
| MARIO task 1 | OCT B-scan pairs from two visits of one eye | 29,847 pairs, 136 patients; labels reduced / stable / worsened | Closest public task to the lab task. Split by patient into pool (68), validation (34) and test (34). |
| DRAC 2022 | OCTA, wide field | 611 images; diabetic retinopathy grade | OCTA model choice. No pairs; split by image. |
| OCTA-500 | OCTA en-face, 3 mm and 6 mm | 500 images; disease labels for all eyes. 3 mm: 200 eyes (160 normal, 29 DR, 6 AMD, 5 CNV). 6 mm: 300 eyes (91 normal, 43 AMD, 11 CNV, 155 other diseases) | Vessel measurements (all 500). Normal against disease (3 mm and 6 mm). AMD or CNV against normal (6 mm). Depth layers. |

Tasks: `two` (MARIO: reduced against stable or worsened; DRAC: no retinopathy against any; OCTA-500: normal against any disease), `three` (all three classes) and `amd` (OCTA-500 6 mm: AMD or CNV against normal).

## 4. Main results

All numbers are mean test AUC (1.0 = perfect, 0.5 = chance). "k" is the number of labeled cases per class.

### 4.1 Which pretrained model (stage 1 and RETFound)

| Model | MARIO two-class, k = 25 | DRAC two-class, k = 25 |
|---|---|---|
| **MIRAGE-Large** (trained on OCT) | **0.822** | not run (OCT model) |
| BiomedCLIP | 0.779 | 0.834 |
| EfficientNet-B5 (ImageNet) | 0.712 | 0.824 |
| RETFound (OCT weights on MARIO; DINOv2 weights on DRAC) | 0.711 | 0.835 |
| DINOv3 ViT-L (natural images) | 0.698 | 0.885 |
| DINOv2 ViT-L | 0.693 | **0.904** |
| DINOv3 ViT-L (satellite images) | 0.612 | **0.899** |

- **OCT:** MIRAGE is the best model at every k.
- **OCTA:** DINOv2 and the two DINOv3 versions are best, and they are close to each other.
- The best model depends on the image type. For example, the satellite weights are the worst on OCT and among the best on OCTA.

### 4.2 Which training method (stage 2, MARIO two-class)

| Method | k = 12 | k = 25 | k = 100 | All labels |
|---|---|---|---|---|
| MIRAGE, fixed + logistic regression | 0.786 | 0.822 | 0.879 | 0.936 |
| **MIRAGE + LoRA fine-tuning** | **0.849** | **0.863** | **0.898** | **0.961** |
| MIRAGE + self-training | 0.764 | 0.793 | 0.852 | – |
| MIRAGE + local change feature | 0.785 | 0.823 | 0.880 | 0.937 |
| Lab network, random start | – | 0.542 | 0.725 | 0.936 |
| Lab network, ImageNet start | – | 0.743 | 0.856 | 0.936 |

- **LoRA on MIRAGE is the best method at every k.** On all 15 draws where both used the same labeled cases, it is higher than fixed features.
- **The lab's network needs many labels.** With all 13,201 labeled pairs it equals fixed MIRAGE features. With 25 pairs per class it is near chance from a random start.
- **Self-training and the local change feature do not help.**
- **Labels needed.** With LoRA, 25 pairs per class give about 90% of the all-label AUC on this public task.

### 4.3 Vessel measurements on OCTA-500 (stage 3)

| Measure | 3 mm | 6 mm |
|---|---|---|
| Vessel area (share of the image) | 8.3% | 9.0% |
| Vessel length | 30 mm | 81 mm |
| Fractal dimension | 1.42 | 1.46 |
| Dice against the large-vessel labels | 0.83 | 0.86 |

The vessel network (from the vessel segmentation project) finds large vessels, not capillaries. These values are a reference for the lab data.

### 4.4 Normal against disease on OCTA-500, 3 mm (2026-11-29)

Mean test AUC. k = 12 is the largest possible (20 diseased eyes in the pool). The test set has 60 eyes, 12 of them diseased.

| Features | k = 12 | All labels |
|---|---|---|
| **DINOv3 ViT-L (satellite images)** | **0.912** | 0.922 |
| BiomedCLIP | 0.884 | 0.911 |
| DINOv3 ViT-L (natural images) | 0.867 | **0.944** |
| RETFound-DINOv2 | 0.849 | 0.859 |
| DINOv2 ViT-L | 0.848 | 0.899 |
| EfficientNet-B5 (ImageNet) | 0.762 | 0.826 |
| Vessel measurements (4 numbers) | 0.644 | 0.670 |

- DINOv3 is again among the best on OCTA. The ranges of the top five models overlap, so the order is not certain.
- The four vessel measurements alone are weak (0.67).
- Controls with shuffled labels: 0.49 to 0.51 (300 shuffles; 10 shuffles were too noisy on 60 test eyes).

### 4.5 Procedure for a small labeled set (2026-11-29; `report.md` section 11)

The lab set cannot give a validation set. So the settings were fixed in advance (LoRA: 50 training steps; logistic regression: C = 10) and the procedure was tested on MARIO at the lab's size.

| Result | k = 12 (24 pairs) | k = 25 (50 pairs) |
|---|---|---|
| LoRA with 50 fixed steps, no validation set: test AUC | 0.846 | 0.861 |
| LoRA with the checkpoint chosen on 1,000 validation cases (stage 2) | 0.849 | 0.863 |
| Fixed features + logistic regression, same draws | 0.821 | 0.837 |
| Cross-validation by patient on 15 patients, logistic regression: mean score minus true score | −0.07 | −0.04 |
| Range that contains 95% of these differences | −0.36 to +0.14 | −0.18 to +0.09 |
| Share of small sets whose 95% interval lies above 0.5 (real labels / shuffled labels) | 53% / 6.5% | 93% / 5% |

- LoRA does not need a validation set: 50 fixed steps lose at most 0.003 AUC. It stays the recommended method (it beats logistic regression on all 10 draws).
- A cross-validated score on 50 pairs is on average slightly too low, and one score can be off by about 0.2.
- With about 25 pairs, a real signal is found in only half of the small sets.

### 4.6 Depth layers on OCTA-500 3 mm (2026-11-29; `report.md` section 10.4)

Each layer (full, inner, outer retina) encoded separately and joined: no clear difference from the best single layer (inner retina) by the rule fixed in advance. Joined is never lower, so it stays the method for the lab's OCTA.

### 4.7 OCTA-500 6 mm: AMD or CNV against normal (2026-11-29; `report.md` sections 10.5 and 10.6)

300 eyes. Test set for the AMD task: 27 normal, 15 AMD or CNV. Mean test AUC, k = 25:

| Model | Inner retina only | Three layers joined |
|---|---|---|
| **DINOv2 ViT-L** | 0.735 | **0.856** |
| DINOv3 ViT-L (natural images) | 0.694 | 0.844 |
| BiomedCLIP | 0.764 | 0.843 |
| DINOv3 ViT-L (satellite images) | 0.715 | 0.772 |
| EfficientNet-B5 (ImageNet) | 0.784 | not run |
| Vessel measurements (4 numbers) | 0.699 | – |

- **The layers matter for AMD.** The inner-retina image alone is the weakest layer, as expected (CNV lies below it). Joining the three layers adds 0.06 to 0.15 AUC. The best single layer changes with the model, and joined is always within 0.02 of it.
- Normal against any disease is harder on 6 mm (best 0.81 with all labels), because 96 eyes have many different "other" diseases.
- Controls with shuffled labels: 0.49 to 0.51.
- **Over all four OCTA tasks** (DRAC, OCTA-500 3 mm, 6 mm two tasks), DINOv2 is the best or within 0.02 of the best on three, and DINOv3 (natural images) is within 0.03 of the best on all four. No model is best everywhere.

## 5. Recommendation for the lab data

1. **OCT pairs:** MIRAGE-Large with LoRA. The input is the before and after features and their difference, followed by a linear layer.
2. **OCTA pairs:** DINOv2 ViT-L, with each layer image encoded separately and the features joined; DINOv3 (natural images) as the second model. Chosen over four OCTA tasks (section 4.7). Still to be confirmed on OCTA pairs, because no public OCTA pair data exists.
3. **Not recommended for 50 images:**
   - the two-EfficientNet network trained from scratch;
   - self-training.
4. **No validation set needed.** LoRA with 50 fixed training steps; score by leave-one-patient-out cross-validation (`scripts/small_set.py eval`). Tested on MARIO (section 4.5).
5. **OCTA layers:** encode each layer image separately and join the features. On the AMD task this matters more than the choice of model.

## 6. Problems found and fixed

| Problem | Effect | Fix |
|---|---|---|
| MIRAGE's Hugging Face loader does not load the weights, and gives no error (2 of 295 tensors matched). | The first MIRAGE results were from a random network (AUC about 0.53). | The weight file is loaded directly, with a strict check. **Others in the lab who use MIRAGE should check this.** |
| RETFound's own loader is also not strict. | It could hide the same problem. | The same strict check; all RETFound weights loaded correctly. |
| The shuffled-label control used one shuffle. | Too noisy (0.607 on one run). | 10 shuffles; controls are now 0.48 to 0.53 (one RETFound run on DRAC: 0.55). |
| A pandas version change dropped the label column when the training script sampled validation cases. | The first two LoRA runs stopped at once. | Sampling rewritten; the two runs were repeated. |
| The OCTA-500 images in `vessel_segmentation/data/` are turned 90° (3 mm) or 270° (6 mm) compared with the copy that has vessel labels. | The first Dice check gave 0.1. | The check now turns the labels. The measurements do not depend on orientation. **The vessel segmentation project should know this.** |

## 7. Limits

- **MARIO labels are not response labels.** They describe the change in disease activity on OCT between two visits. This is related to the response to injections but not the same.
- **No public OCTA pair dataset exists.** So the OCTA model choice comes from single images (DRAC), not from pairs.
- **DRAC is split by image, not by patient.** Its numbers may be slightly too high.
- **OCTA-500 test sets are small:** 12 diseased eyes in 3 mm, 15 AMD or CNV eyes in 6 mm. The ranges are wide. OCTA-500 has no patient number, so its split is by eye.
- **The trained-network results use 5 draws**, against 100 for fixed features, so they are less certain.
- **Only the two-class task was used for the trained networks.**

## 8. Waiting on

| Item | Who | Then |
|---|---|---|
| Definition of "responder" | Dr. Ali | Final task definition (two classes or three) |
| What the 50 images are (pairs or single images; OCT, OCTA or both) | Bo, Dr. Ali | Training setup for the lab data |
| Whether the 1,033 pairs of the 2026 paper can be used | Bo, Dr. Ali | Much more training data, if yes |
| The lab data | Bo, Dr. Ali | First run: MIRAGE + LoRA on OCT pairs, DINOv3 or DINOv2 on OCTA pairs |

## 9. Files

| Path | Content |
|---|---|
| `report.md` | Full results, methods and limits of stages 1 to 3 |
| `experiment_log.md`, `results/summary.csv` | All tables, built by `scripts/summarize.py` from the result files |
| `figures/` | AUC against number of labels, per dataset and task |
| `scripts/` | All code: download, index, features, few-label tests, training, queue, vessel measurements, small-set procedure |
| `results/fewshot/`, `results/trained/`, `results/vessel/` | Result files of every run |
| `README.md` | How to rebuild the setup |

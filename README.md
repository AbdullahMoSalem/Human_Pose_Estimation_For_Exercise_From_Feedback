# Human Pose Estimation for Exercise Form Feedback

A computer-vision system that watches a workout video, tracks the body's joints, counts reps, and tells you what's wrong with your form: "not going low enough", "hips are sagging", "you are swinging your body".

It runs on our own **HRNet-W32** pose model, fine-tuned on the MPII Human Pose dataset and improved with **DARK sub-pixel decoding**.

> Team project for DMET 901 Computer Vision, German University in Cairo.
> **Team:** Mariam Elhariry · Nedal Sameh · Abdullah Salem

![Form coach on a push-up clip](assets/demo_pushup.gif)

*The coach on a push-up clip from the labelled test set: skeleton, elbow angle, rep counter and the cue for each rep. Longer clip: [`assets/demo_pushup.mp4`](assets/demo_pushup.mp4).*

## Results at a glance

| | |
|---|---|
| **Pose accuracy (MPII, 2,889 held-out people)** | **91.7% PCKh@0.5** · 39.3% PCKh@0.1 |
| **Improvement from DARK decoding** (same weights) | PCKh@0.1 **+2.2 points** (95% CI +1.9 to +2.6) · lower angle error at knee, elbow and hip |
| **Joint-angle error** (all validation people) | median 4.3° (knee) · 5.5° (elbow) · 4.9° (hip) |
| **Form judgement** (142 labelled side-view clips) | 58.5% accuracy with published coaching limits → **~67%** with limits learned on other people |

## How it works

```
video frame
  → Faster R-CNN person box
  → our HRNet-W32 (fine-tuned on MPII) → 16 joint heatmaps
  → DARK sub-pixel decoding + flip test → joint coordinates
  → temporal smoothing → joint angles → rep segmentation
  → exercise rules (squat, push-up, bicep curl, lunge)
  → annotated video + per-rep report
```

The coach is built for **side-view** clips. It checks the camera angle first and refuses to judge front or back views instead of guessing: every front-view test clip was refused.

## Repository structure

```
1-proposal/        Milestone 1: problem, dataset study, model choice, evaluation plan
2-hrnet-training/  Milestone 2 (part 1): fine-tuning HRNet-W32 on MPII
3-form-coach/      Milestone 3 (part 2, final): DARK improvement + the form coach
assets/            demo GIF and video
```

### Milestone 1: Proposal
Defines the problem (exercise form feedback from a single camera), compares pose datasets and models, and commits to the evaluation plan: PCKh@0.5 overall and per joint, plus joint-angle error in degrees.

### Milestone 2: Training the pose model
[`2-hrnet-training/milestone2_hrnet_mpii.ipynb`](2-hrnet-training/milestone2_hrnet_mpii.ipynb)

- **Model:** HRNet-W32, a top-down heatmap model, written in pure PyTorch and initialised from COCO-pretrained weights (MMPose).
- **Data:** MPII Human Pose, 28,883 annotated people. 25,994 are used for training and 2,889 held out for validation, split by image.
- **Training:** 20 epochs on 2× Tesla T4. The backbone is frozen for the first 3 epochs, then the whole network is fine-tuned. Heatmap MSE loss with mixed precision.
- **Result:** 91.4% PCKh@0.5 (92.3% on the gym-exercise subset). Weakest joints are ankles (83.5%) and wrists (87.4%).
- **Baseline:** MediaPipe BlazePose on the same 12 limb joints scored 63.3% vs 90.2% for our model.

The notebook's outputs are cleared to keep the repo small. All numbers and figures from the full run are in [`2-hrnet-training/results/`](2-hrnet-training/results/).

### Milestone 3: Improvement and form coach

**1. DARK decoding**: [`3-form-coach/1_before_after_dark.ipynb`](3-form-coach/1_before_after_dark.ipynb)

Standard decoding reads the joint position from the brightest heatmap pixel plus a quarter-pixel shift. DARK (Zhang et al., CVPR 2020) fits a Gaussian around the peak to find the sub-pixel position. Same model, same weights, same split and same metric, so the comparison is fair:

| Metric (flip test) | Before | After | Gain |
|---|---|---|---|
| PCKh@0.5 | 91.42 | 91.74 | +0.32 |
| PCKh@0.1 (strict) | 37.10 | 39.32 | **+2.22** |

Bootstrap confidence intervals exclude zero for both. The biggest gains are on elbows (+3.5) and wrists (+2.6) at PCKh@0.1, which matters for curls and push-ups.

**2. Form coach**: [`3-form-coach/2_form_coach.ipynb`](3-form-coach/2_form_coach.ipynb)

Tested on the labelled *Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels* (Mendeley Data, 26 people, CC BY 4.0):

- **Rep counting and coverage:** 2,411 reps counted across 220 clips. 95.9% of side-view clips were judged.
- **Good vs bad form with published coaching limits:** 58.5% accuracy. It's strong at catching bad form (77% recall) but strict on good form.
- **Learning the limits from data**, tested only on people never used for tuning (5-fold, split by person), brought accuracy to about **67%**. Push-ups improved most: 55.8% → 83.7%.

| Version (142 clips) | Accuracy | Bad form caught | Good form passed |
|---|---|---|---|
| Published limits, any failing rep | 58.5% | 77.1% | 40.3% |
| Published limits + learned share of failing reps | 66.9% | 61.4% | 72.2% |
| Learned limits + learned share | 65.5% | 64.3% | 66.7% |
| Logistic regression | 66.2% | 58.6% | 73.6% |

Detailed results are in [`3-form-coach/results/`](3-form-coach/results/).

## Limitations

- Joint angles are measured in 2D, so the coach only works reliably from a side view.
- Some cues are hard to see in 2D. "Not going low enough" on push-ups was flagged equally often on good and bad clips.
- The labelled test set is small (26 people), so the form-accuracy numbers have wide uncertainty.

## Running it

Everything was built and run on **Kaggle** (GPU T4 ×2, Internet on). Each notebook's first cell explains its setup.

### Download the trained model (skip training)

The fine-tuned weights are attached to the **[v1.0 release](https://github.com/AbdullahMoSalem/Human_Pose_Estimation_For_Exercise_Form_Feedback/releases/tag/v1.0)**:

**⬇️ [`hrnet_w32_mpii_best.pth`](https://github.com/AbdullahMoSalem/Human_Pose_Estimation_For_Exercise_Form_Feedback/releases/download/v1.0/hrnet_w32_mpii_best.pth)**: HRNet-W32 fine-tuned on MPII (PCKh@0.5 = 91.7%)

To use it with the Milestone 3 notebooks, either:
- **On Kaggle:** upload the file as a Kaggle dataset and add it as an input. The notebooks search `/kaggle/input` for `hrnet_w32_mpii_best.pth` automatically.
- **Anywhere else:** set `CKPT_PATH` in the notebook's config cell to where you saved the file.

You don't need the official OpenMMLab checkpoints; the notebooks download those themselves when needed.

### Or train it yourself

1. **Milestone 2:** add the MPII images dataset (`harshpatel66/mpii-human-pose`) and run all. It saves `hrnet_w32_mpii_best.pth`.
2. **Milestone 3:** add the Milestone 2 notebook (or the downloaded weights) as an input, then run either notebook. The form coach takes your own `.mp4` clips or the labelled Mendeley dataset.

**Full runs with every output on Kaggle:** [Milestone 2](https://www.kaggle.com/code/abdullahmohamedsalem/cv-milestone-2) · [Milestone 3: before/after](https://www.kaggle.com/code/abdullahmohamedsalem/cv-milestone-3-15-mins) · [Milestone 3: form coach](https://www.kaggle.com/code/abdullahmohamedsalem/cv-milestone-3-form-coach-vol-3)

## Credits

- **MPII Human Pose:** Andriluka et al., *2D Human Pose Estimation: New Benchmark and State of the Art Analysis*, CVPR 2014
- **HRNet:** Sun et al., *Deep High-Resolution Representation Learning for Human Pose Estimation*, CVPR 2019. Pretrained weights from [MMPose](https://github.com/open-mmlab/mmpose).
- **DARK:** Zhang et al., *Distribution-Aware Coordinate Representation for Human Pose Estimation*, CVPR 2020
- **Labelled exercise videos:** *Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels*, Mendeley Data, CC BY 4.0. The demo clip comes from this dataset.

## Tech

Python · PyTorch · torchvision · OpenCV · NumPy · SciPy · pandas · scikit-learn · Matplotlib · Kaggle (GPU T4 ×2)

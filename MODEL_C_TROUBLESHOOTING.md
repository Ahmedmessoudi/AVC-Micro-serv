# Diagnostic and Fix Plan — Model C (Triclass)

## What the notebook shows
- Validation F1 by class is strong for Normal (~0.83) and acceptable for AVC_Ischemique (~0.63), but near zero for Hemorrhage (~0.01).
- Confusion matrices show most Hemorrhage cases predicted as AVC_Ischemique, both on internal validation and external hemorrhage test.
- Training curves plateau with macro F1 around ~0.48, so the model is not learning a clean separation for Hemorrhage.

## Likely causes
1. **Class imbalance + wrong boost**: the current boost is applied to class 1 (AVC_Ischemique), not class 2 (Hemorrhage). This pushes the model toward ischemic and makes hemorrhage under-trained.
2. **Distribution shift**: hemorrhage images come from a different dataset and may have different contrast/texture. The model learns a strong ischemic decision boundary and collapses hemorrhage into it.
3. **Augmentation too strong for hemorrhage**: heavy rotations/erasing can degrade hyperdense patterns that define hemorrhage.

## Fixes to try (priority order)
### 1) Boost Hemorrhage class in the loss
Apply the boost to class 2 (Hemorrhage), not class 1.
- In the Model C section of [training_pipeline.ipynb](training_pipeline.ipynb), change:
  - `boost_idx=1` to `boost_idx=2`
  - increase `boost` to 2.5 or 3.0
- In the Python script [ml/training/train_cnn_multiclass.py](ml/training/train_cnn_multiclass.py), change:
  - `boost_idx=1` to `boost_idx=2`
  - `boost_factor=2.0` to 2.5 or 3.0

### 2) Rebalance the class mix
- Reduce ischemic dominance or increase hemorrhage weight:
  - Decrease ischemic samples (cap similar to Normal) OR
  - Increase hemorrhage samples if available.
- Keep the Normal cap at 900, but verify the final class counts before training.

### 3) Soften augmentations for hemorrhage
- Reduce `RandomErasing` and `RandomRotation` for the triclasse model.
- You can keep strong augmentation for ischemic in a separate binary model, but use a gentler pipeline for the multi-class head.

### 4) Use a two-stage classifier
If hemorrhage continues to collapse into ischemic:
- Stage 1: binary Normal vs Stroke (combine all stroke images).
- Stage 2: subtype Ischemique vs Hemorrhage using only stroke images.
This usually improves sensitivity for rare hemorrhage patterns.

### 5) Validate labels and paths
- Confirm all hemorrhage images are being loaded as class 2.
- Verify that folder names match exactly and contain valid images.

## Quick checklist before re-training
- [ ] Update `boost_idx=2` for Model C
- [ ] Re-check class counts after sampling and caps
- [ ] Run one short training (5-8 epochs) to confirm Hemorrhage recall improves

If you want, I can apply these changes directly in the notebook and training scripts.
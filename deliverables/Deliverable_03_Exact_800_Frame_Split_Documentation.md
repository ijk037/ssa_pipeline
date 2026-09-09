# Deliverable 3: Exact 800-Source-Frame Split Documentation

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Reference Code:** `train.py` (Lines 18–187)  

---

## 1. Executive Derivation: Why 800 Frames Produce 3,865 Patches and 773 Test Patches

A common question during review is:  
> *"If there are 800 source frames and an 80/20 split is performed, why does the test set contain 773 patches instead of 800 or 160?"*

**The Mathematical Explanation:**
1. The unit of raw observation is the **Telescope Image Frame** ($512 \times 512$ or $640 \times 640$ pixels).
2. The unit of machine learning classification is the **Localized Image Patch** ($64 \times 64$ pixels).
3. A single astronomical image frame frequently contains multiple debris candidates, or candidates located too close to image borders that must be rejected. Furthermore, for every valid positive debris patch extracted, a corresponding hard-negative background patch is sampled from the same frame to maintain a balanced $50/50$ training prior.
4. Therefore, $800$ raw source frames yield **$3{,}865$ total valid patches**.
5. Applying an $80/20$ split to the total patch population results in:
   $$\text{Training Set} = \text{int}(0.80 \times 3{,}865) = 3{,}092\text{ patches}$$
   $$\text{Withheld Test Set} = \text{int}(0.20 \times 3{,}865) = 773\text{ patches}$$

---

## 2. Ingestion Pipeline & Raw Dataset Accounting

The dataset ingestion protocol is implemented in `train.py` within the `RealDebrisDataset` class:

```
                      Raw Optical Ingestion (800 Frames)
                                      │
         ┌────────────────────────────┴────────────────────────────┐
         ▼                                                         ▼
   Kaggle Archive                              Roboflow Archive
  (`datasets/archive.zip`)                    (`datasets/archive (1).zip`)
  - Subfolder: `debris-detection/train/`      - Subfolder: `train/images/`
  - Annotation: `train.csv` (ImageID, bboxes)  - Annotation: Normalized YOLO `.txt`
  - Frames Ingested: 400                      - Frames Ingested: 400
         │                                                         │
         └────────────────────────────┬────────────────────────────┘
                                      │
                         Boundary Margin Rejection
                     (Patches with centroid within 32 px
                         of frame border are excluded)
                                      │
                        Balanced Patch Extraction
                     (For each valid positive bounding box,
                     one hard-negative background patch is
                     sampled avoiding debris locations)
                                      │
                                      ▼
                        3,865 Total Compiled Patches
                        - 1,933 Debris Positive Patches
                        - 1,932 Background Negative Patches
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
      80% Training Set                              20% Withheld Test Set
     3,092 Total Patches                              773 Total Patches
    (1,546 Debris, 1,546 Background)               (387 Debris, 386 Background)
```

---

## 3. Boundary Margin Filtering Rules

To ensure that every patch extracted for CNN inference has clean spatial support without artificial zero-padding, boundary filtering is enforced in `train.py` (Lines 64–66 and 124–126):

```python
# Kaggle frames (512 x 512):
if 32 <= yc < 480 and 32 <= xc < 480:
    patch = img[yc-32:yc+32, xc-32:xc+32]
    self.patches.append(patch.astype(np.float32) / 255.0)
    self.labels.append(1)

# Roboflow frames (640 x 640):
if 32 <= yc < 608 and 32 <= xc < 608:
    patch = img[yc-32:yc+32, xc-32:xc+32]
    self.patches.append(patch.astype(np.float32) / 255.0)
    self.labels.append(1)
```

Any object centroid within 32 pixels of the top, bottom, left, or right image boundary is discarded. This eliminates edge artifacts from biasing model weights.

---

## 4. Stratified Split and Zero Leakage Verification

In `report.py` (Lines 56–61) and `train.py` (Lines 182–187), the split is computed deterministically:

```python
indices = list(range(len(train_dataset)))          # len = 3865
val_size = int(0.2 * len(train_dataset))            # int(0.2 * 3865) = 773
train_idx, val_idx = indices[val_size:], indices[:val_size]  # train: 3092, test: 773
```

- **Training Partition:** Indices `773` through `3864` ($3{,}092$ patches).
- **Test Partition:** Indices `0` through `772` ($773$ patches: $386$ background, $387$ debris).
- **No Overlap:** $\text{train\_idx} \cap \text{val\_idx} = \emptyset$.
- **Augmentation Insulation:** Random horizontal flips, vertical flips, and rotations are gated strictly by `if self.is_train:` (`train.py`, Lines 163–169). The $773$ test patches are never subjected to stochastic augmentation.

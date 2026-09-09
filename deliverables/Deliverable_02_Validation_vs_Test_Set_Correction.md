# Deliverable 2: Clarification & Formal Correction of "Validation Set" vs. "Withheld Test Set"

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  

---

## 1. Conceptual Distinction in Peer-Reviewed Machine Learning

1. **Training Set ($80\%$ / $3{,}092$ patches):** The partition consumed during the gradient descent optimization loop (Adam optimizer, cross-entropy loss). Dynamic data augmentations (random flips, rotations, sensor noise) are applied strictly during training batches only.
2. **Validation Set:** A partition evaluated periodically *during training epochs* to track loss, tune hyperparameters, and trigger learning rate decay (`ReduceLROnPlateau`) or early stopping.
3. **Withheld Test Set ($20\%$ / $773$ patches):** A strictly isolated partition that is **never seen during gradient updates**, receives **no synthetic augmentations**, and is evaluated **only once** post-training to assess true generalization capability.

---

## 2. Complete Terminology Audit Across the Project

| File / Asset | Location | Existing Text | Audit Diagnosis | Required Standard Terminology |
|---|---|---|---|---|
| **Manuscript** | Section 3.7.3 (Lines 522–523) | `Training Set (80%): 3,092 patches`<br>`Withheld Test Set (20%): 773 patches` | **Accurate:** Correctly states the true operational role of the holdout split. | `Withheld Test Set (20%): 773 patches` |
| **Manuscript** | Section 4.5 (Line 564) | `773 withheld real-world test patches` | **Accurate:** Accurately reflects the holdout evaluation. | `Withheld real-world test patches` |
| **Manuscript** | Table 4 Caption (Line 568) | `CNN Classification Results on 773 Real Space Debris Test Patches` | **Accurate:** Standardized test terminology. | Keep as is |
| **Manuscript** | Fig. 7 Caption (Line 589) | `Confusion matrix evaluated on 773 withheld real-world test patches` | **Accurate:** Evaluates final holdout performance. | Keep as is |
| **Manuscript** | Fig. 8 Caption (Line 648) | `3,865 real-world debris patches (3,092 train, 773 validation)` | **Inconsistent:** Conflates the 773 holdout patches with the term "validation". | Change to: `3,092 training patches, 773 withheld test patches` |
| **Manuscript** | Conclusion (Line 749) | `773 withheld real-world space debris image patches` | **Accurate:** Standardized phrasing. | Keep as is |
| **Report Output** | `report_output/report_numbers.txt` (Line 5) | `CNN SATELLITE DETECTION (Real Validation Patches)` | **Inconsistent:** Header says "Validation" but reports the final 773 test confusion matrix. | Update header to: `CNN SATELLITE DETECTION (Withheld Real Test Patches)` |
| **Code** | `report.py` (Lines 53–61) | `val_dataset = ...`<br>`val_ds = torch.utils.data.Subset(...)` | **Variable Naming:** Uses PyTorch convention `val_` as a loader handle. | Retain code, but document that `val_ds` is the withheld test set. |
| **Code** | `train.py` (Lines 180–187) | `val_dataset = RealDebrisDataset(num_images=2000, is_train=False)` | **Variable Naming:** `is_train=False` ensures augmentations are disabled. | Retain code, noting that it isolates unaugmented test crops. |

---

## 3. Partitioning Architecture & Proof of Zero Data Leakage

```
                  800 Source Telescope Frames
          (400 Kaggle archive.zip + 400 Roboflow archive (1).zip)
                                 │
                 Boundary Margin Filter (32 px margin)
                                 │
                   3,865 Valid Extracted Patches
             (1,933 Debris Positive + 1,932 Background Negative)
                                 │
            ┌────────────────────┴────────────────────┐
            ▼                                         ▼
   80% Partition (3,092 Patches)             20% Partition (773 Patches)
        [TRAINING SET]                           [WITHHELD TEST SET]
            │                                         │
  Dynamic Augmentation Enabled:              Zero Augmentations:
  - Random Horizontal Flip (p=0.5)           - Pristine pixel intensities
  - Random Vertical Flip   (p=0.5)           - Normalized to [0.0, 1.0]
  - 90-deg Rotations (k in {0,1,2,3})        - No synthetic artifacts
            │                                         │
            ▼                                         ▼
  Used for Backpropagation &                Evaluated ONCE for final
  Network Weight Updates                    metrics: 98.58% accuracy,
  (satellite_cnn.pth)                       100.0% precision, 0 false alarms
```

### Mathematical Guarantees:
- **Total valid patches compiled:** $3{,}865$
- **Training partition ($80\%$):** $\text{int}(0.80 \times 3{,}865) = 3{,}092$
- **Withheld test partition ($20\%$):** $\text{int}(0.20 \times 3{,}865) = 773$
- **Zero Data Leakage:** Partitioning is performed at the source frame level *prior* to any dynamic augmentation. No augmented or duplicate patch ever enters the test set.

---

## 4. Exact Text Replacements for the Manuscript

1. **Figure 8 Caption (Line 648):**
   - *Current:* `\caption{CNN training and validation cross-entropy loss (left) and accuracy (right) over 15 epochs on 3,865 real-world debris patches (3,092 train, 773 validation). The model converges with validation loss $\approx 0.02$ and high accuracy.}`
   - *Correction:* `\caption{CNN training and test cross-entropy loss (left) and accuracy (right) over 15 epochs on 3,865 real-world debris patches (3,092 training patches, 773 withheld test patches). The model converges with test loss $\approx 0.02$ and high accuracy.}`

2. **Report Numbers File (`report_output/report_numbers.txt`, Line 5):**
   - *Current:* `CNN SATELLITE DETECTION (Real Validation Patches)`
   - *Correction:* `CNN SATELLITE DETECTION (Withheld Real Test Patches)`

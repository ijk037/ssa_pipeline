# Deliverable 9: CNN 98.58% Result Reproducibility Guide

**Project Title:** Autonomous Space Situational Awareness (SSA) Pipeline  
**Author:** Ishpreet Kaur  
**Faculty Mentor:** Dr. Dibakar Sinha  
**Target Manuscript:** `ssa_pipeline.txt`  
**Standalone Verification Script:** `deliverables/reproduce_cnn_98_58.py`  
**Weights File:** `satellite_cnn.pth` ($4.22\text{ MB}$)  

---

## 1. Overview & Verification Objective

This guide documents the reproduction protocol for the $98.58\%$ CNN classification result reported in Table 4 and Fig. 7 of the manuscript.

The evaluation executes **directly on the saved PyTorch model weights (`satellite_cnn.pth`)** across the $773$ withheld real-world test patches, verifying:
1. Overall Accuracy: **98.58%**
2. Precision: **100.00%** (0 false alarms)
3. Recall: **97.16%** (11 missed detections)
4. F1-Score: **98.56%**
5. Confusion Matrix: $\begin{bmatrix} 386 & 0 \\ 11 & 376 \end{bmatrix}$

---

## 2. One-Line Execution Command

To reproduce these metrics on your machine:
```powershell
cd "D:\vsc\ssa - Copy"
python deliverables/reproduce_cnn_98_58.py
```
Evaluation takes $\approx 3\text{ seconds}$ on CPU and requires no network access.

---

## 3. Mathematical Verification of Metrics

Given the evaluated test confusion matrix on the 773 holdout patches:
- **True Negatives ($TN$ - Background correctly classified):** $386$
- **False Positives ($FP$ - Background misclassified as debris):** $0$
- **False Negatives ($FN$ - Debris misclassified as background):** $11$
- **True Positives ($TP$ - Debris correctly classified):** $376$

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} = \frac{376 + 386}{773} = \frac{762}{773} = \mathbf{98.5769\% \approx 98.58\%}$$

$$\text{Precision} = \frac{TP}{TP + FP} = \frac{376}{376 + 0} = \mathbf{100.00\%}$$

$$\text{Recall} = \frac{TP}{TP + FN} = \frac{376}{376 + 11} = \frac{376}{387} = \mathbf{97.1576\% \approx 97.16\%}$$

$$\text{F1-Score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \times 1.0 \times 0.971576}{1.0 + 0.971576} = \mathbf{98.5583\% \approx 98.56\%}$$

These numbers exactly match Table 4 in the manuscript and `report_output/report_numbers.txt`.

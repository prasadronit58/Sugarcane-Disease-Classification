# Multi-Modal Sugarcane Diagnostic Expert System

A multi-modal deep learning expert system that diagnoses **6 sugarcane disease states** by fusing **EfficientNet-B1** visual leaf analysis with **TabNet** agronomic contextual reasoning through a **Dynamic Biologically-Informed Fusion Algorithm (11 heuristic logic gates)**—deployed as an interactive Streamlit web application with explainable decision flags.

---

## Why Multi-Modal?

Vision-only CNNs miss diagnostic cues that human pathologists rely on in the field:
* **Visual ambiguity:** Yellow Leaf Disease and Red Rot share overlapping reddening/yellowing leaf symptoms—in fact, **Yellow → Red Rot (18 samples)** is the single largest visual misclassification in our EfficientNet-B1 evaluation matrix.
* **Environmental confounding:** Drought stress and basal leaf senescence can mimic biotic disease.
* **Invisible symptoms:** Pathognomonic markers of Red Rot—sour odor and internal red tissue with white transverse bands—are inside the stalk and invisible to a leaf photo.

---

## System Architecture

1. **Visual Branch (`Final_CNN.ipynb` → `best_model.pth`)**
   * **Model:** Fine-tuned `efficientnet_b1` (`timm`) with a 6-class linear classifier head.
   * **Preprocessing:** Resize to `240 × 240`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   * **Dataset:** [Sugarcane Plant Diseases Dataset (Kaggle)](https://www.kaggle.com/datasets/akilesh253/sugarcane-plant-diseases-dataset) — 6 classes (`BacterialBlights`, `Healthy`, `Mosaic`, `RedRot`, `Rust`, `Yellow`).

2. **Agronomic Context Branch (`tabnetfinalcode.ipynb` → `tabnet_sugarcane_model_PRETRAINED.zip`)**
   * **Features:** 14 ternary (`Yes` / `No` / `Unknown`) environmental, phenological, and stalk-dissection indicators encoded via `tabnet_label_encoders.pkl`.
   * **4-Stage Synthetic Training Pipeline:**
     1. **Seed Data Generation:** 6,000 rule-based rows (1,000 per class) encoding domain rules (e.g., rain-conditioned ooze, age-conditioned Mosaic stunting, sour-smell → internal-band cascade) and physical reality constraints.
     2. **TVAE Expansion (SDV):** Expanded to **50,000 rows** (`epochs=300`, `batch_size=500`), achieving **95.45% overall quality** (Column Shapes: 96.82%, Column Pair Trends: 94.09%).
     3. **Supervised TabNet Optimization:** Stratified 80/20 split (`n_d=32`, `n_a=32`, `n_steps=5`, `gamma=1.5`, `cat_emb_dim=5`, `mask_type='sparsemax'`, StepLR scheduler).
     4. **Self-Supervised Pre-training + Fine-Tuning:** `TabNetPretrainer` (`gamma=1.1`, early stop epoch 24 / best val loss epoch 14) transferred via `from_unsupervised=pretrainer` to `TabNetClassifier` (early stop epoch 47 / best val acc epoch 27).

3. **Dynamic Multi-Modal Fusion Engine (`app.py`)**
   * **Input Sanitization:** If `does_split_cane_smell_sour == 'Unknown'`, internal stalk observations are forced to `'Unknown'` (physically impossible to observe without splitting the cane).
   * **Baseline Weights:** `w_CNN = 0.80`, `w_TabNet = 0.20`.
   * **Priority Gate Cascade (Gates 0–10):** Evaluates data quality first, then biological contradictions/vetoes, then confirmatory symptom catalysts, L1-renormalizes modified TabNet probabilities, computes `fused_probs = (cnn_probs * w_CNN) + (tab_probs * w_TabNet)`, and outputs a human-readable `logic_flag`.

### Logic Gates Summary

| Gate | Name | Trigger Summary | Action on `tab_probs` | Weights (`CNN / TabNet`) |
|------|------|-----------------|-----------------------|--------------------------|
| **0** | Double Blind Trap | `unknown >= 10` AND `cnn_max_conf < 0.35` | Warning flagged | `0.50 / 0.50` |
| **1** | Lazy Farmer | `unknown >= 10` | None | `0.95 / 0.05` |
| **2** | Bad Photo | `cnn_max_conf < 0.35` | None | `0.20 / 0.80` |
| **3** | Red Rot Biological Veto | CNN top in `{Yellow, RedRot}`, `p(RedRot) > 0.20`, & sour smell or red/white bands | `RedRot × 2.0` | `0.30 / 0.70` |
| **4** | Healthy vs. Mosaic Check | TabNet `Mosaic` + stunted, CNN `Healthy` & `p(Mosaic) < 0.30` | `Mosaic = 0.0` | `0.90 / 0.10` |
| **5** | Drought Stress Filter | TabNet `{Mosaic, Rust}` + dry soil, CNN `Healthy` & `p(Healthy) > 0.60` | Top class `× 0.5` | `0.90 / 0.10` |
| **6** | Blight Catalyst | Either predicts Blight + (rain & morning ooze) or vein split | `Blight × 1.5` | `0.40 / 0.60` |
| **7** | Mosaic Age-Stunting | Either predicts Mosaic + stunted & plant `< 4 months` | `Mosaic × 1.5` | `0.40 / 0.60` |
| **8** | Rust Texture/Location | Either predicts Rust + older leaves & powdery residue | `Rust × 1.5` | `0.40 / 0.60` |
| **9** | Yellow Leaf Catalyst | Either predicts Yellow + midrib yellowing & bunched top | `Yellow × 1.5` | `0.40 / 0.60` |
| **10** | Perfect Health Check | CNN non-Healthy, TabNet `Healthy`, & `No >= 10` | `Healthy × 2.0` | `0.20 / 0.80` |

---

## Model Performance

### Per-Class Metrics

| Class | CNN Recall (`n = 1,993`) | TabNet Precision | TabNet Recall | TabNet F1 | TabNet Support |
|-------|--------------------------|------------------|---------------|-----------|----------------|
| BacterialBlights | 99.38% (477/480) | 0.87 | 0.87 | 0.87 | 1,616 |
| Healthy | 92.99% (292/314) | 0.72 | 0.76 | 0.74 | 2,083 |
| Mosaic | 93.14% (258/277) | 0.87 | 0.83 | 0.85 | 1,692 |
| RedRot | 98.07% (305/311) | 0.89 | 0.88 | 0.88 | 1,714 |
| Rust | 96.43% (297/308) | 0.86 | 0.84 | 0.85 | 1,390 |
| Yellow | 88.12% (267/303) | 0.88 | 0.90 | 0.89 | 1,505 |
| **Overall / Macro** | **95.13% (1,896/1,993)** | **0.85 (macro)** | **0.84 (macro)** | **0.85 (macro)** | **10,000** |

*TabNet overall validation accuracy: **84.04%** on the 10,000-row synthetic validation split. Top 3 TabNet attention features: `is_there_sticky_ooze_morning`, `does_leaf_leave_powdery_residue`, and `is_yellowing_on_midrib`.*

### Evaluation Visuals

#### EfficientNet-B1 (Visual Branch)
*Largest off-diagonal error: **18 Yellow Leaf samples misclassified as Red Rot**, directly motivating Gate 3.*

![CNN Confusion Matrix](CNN%20Final/__results___files/__results___13_0.png)
![CNN Loss Curve](CNN%20Final/__results___files/__results___13_1.png)
![CNN Accuracy Curve](CNN%20Final/__results___files/__results___13_2.png)

#### TabNet (Agronomic Context Branch — Pre-training, Fine-Tuning, Confusion Matrix & Attention Importance)
![TabNet Training & Evaluation Visuals](tabnet_visuals.png)

---

## Repository Structure

```text
├── app.py                                 # Streamlit web app & 11-gate dynamic fusion engine
├── best_model.pth                         # Trained EfficientNet-B1 weights
├── tabnet_sugarcane_model_PRETRAINED.zip  # Pre-trained + fine-tuned TabNet model
├── tabnet_label_encoders.pkl              # Fitted categorical label encoders
├── Final_CNN.ipynb                        # EfficientNet-B1 training & evaluation notebook
├── tabnetfinalcode.ipynb                  # TabNet 4-stage pipeline notebook
├── requirements.txt                       # Python dependencies
├── tabnet_visuals.png                     # TabNet curves, confusion matrix & feature importance
└── CNN Final/__results___files/           # EfficientNet-B1 confusion matrix & training curves
```

---

## Quickstart (Run Locally)

```bash
git clone [https://github.com/prasadronit58/Sugarcane-Disease-Classification.git](https://github.com/prasadronit58/Sugarcane-Disease-Classification.git)
cd Sugarcane-Disease-Classification
pip install -r requirements.txt
streamlit run app.py
```

---

## Limitations & Future Work

* **Synthetic agronomic data:** TabNet is trained on TVAE-expanded rule-based synthetic data (not field-collected farmer surveys); real-world field validation is planned as the next phase.
* **Healthy class F1 (0.74):** Defining "healthy" by the absence of symptoms makes it the hardest class for the tabular model alone.
* **Hand-tuned gate thresholds:** Confidence cutoffs (`0.35`, `0.60`, `0.20`) and multipliers are domain-calibrated; meta-learning optimization is future work.
* **Scope:** Currently covers 6 disease states; future iterations aim to incorporate Smut, Grassy Shoot, and Ratoon Stunting Disease.

---

## Authors & Publication

* **Authors:** Ronit Prasad & Joel Silvan — Vellore Institute of Technology (VIT), Vellore
* **Patent Publication:** *Multi-Modal Sugarcane Disease Diagnosis System with Dynamic Biologically-Informed Fusion* — Indian Patent Application No. `202641089030` (Published July 24, 2026)

## Key References

* Arık, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI.
* Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
* Xu, L., et al. (2019). *Modeling Tabular Data using Conditional GAN*. NeurIPS.
* Akilesh. (2024). *Sugarcane Plant Diseases Dataset*. Kaggle.
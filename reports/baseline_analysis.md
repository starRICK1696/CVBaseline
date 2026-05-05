# Baseline Analysis Report

## Executive Summary

This document presents the analysis of the baseline race classification model trained on the FairFace dataset. The baseline serves as the reference point for all subsequent improvements and modifications to the system.

---

## 1. Task Overview

### 1.1 Problem Statement
The system performs multi-class classification of human faces into 7 race categories:
- White
- Black
- Indian
- East Asian
- Southeast Asian
- Middle Eastern
- Latino

### 1.2 Dataset
- **Source**: FairFace dataset (nateraw/fairface on HuggingFace)
- **Total samples**: ~108,501 images
- **Key feature**: Balanced race distribution (unlike most face datasets)
- **Labels**: Race, Age, Gender

### 1.3 Baseline Model
- **Architecture**: ResNet18 (pretrained on ImageNet)
- **Input size**: 224x224 RGB images
- **Output**: 7-class softmax probabilities
- **Training**: Adam optimizer, CrossEntropy loss

---

## 2. Baseline Results

### 2.1 Overall Metrics

| Metric | Value |
|--------|-------|
| Accuracy | TBD after training |
| F1 Score (macro) | TBD |
| Precision (macro) | TBD |
| Recall (macro) | TBD |
| AUC (macro) | TBD |

### 2.2 Per-Class Performance

| Class | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| White | TBD | TBD | TBD | TBD |
| Black | TBD | TBD | TBD | TBD |
| Indian | TBD | TBD | TBD | TBD |
| East Asian | TBD | TBD | TBD | TBD |
| Southeast Asian | TBD | TBD | TBD | TBD |
| Middle Eastern | TBD | TBD | TBD | TBD |
| Latino | TBD | TBD | TBD | TBD |

### 2.3 Fairness Metrics

| Metric | Value |
|--------|-------|
| Min class accuracy | TBD |
| Max class accuracy | TBD |
| Accuracy gap | TBD |
| ECE (calibration) | TBD |

---

## 3. What the Baseline Reveals About the Task

### 3.1 Task Difficulty
The race classification task presents inherent challenges:

1. **Phenotypic ambiguity**: Race categories are social constructs with fuzzy boundaries. Visual features do not map cleanly to discrete categories.

2. **Intra-class variation**: Each race category contains significant visual diversity due to:
   - Geographic variation within racial groups
   - Mixed heritage individuals
   - Age-related appearance changes
   - Lighting and image quality variations

3. **Inter-class similarity**: Some race pairs share visual features:
   - East Asian / Southeast Asian
   - Middle Eastern / White / Latino
   - Indian / Middle Eastern

### 3.2 Expected Confusion Patterns
Based on the task structure, we anticipate:

1. **High confusion pairs**:
   - East Asian ↔ Southeast Asian (geographic proximity, shared features)
   - Middle Eastern ↔ White (phenotypic overlap)
   - Latino ↔ White (phenotypic overlap)
   - Indian ↔ Middle Eastern (geographic proximity)

2. **Lower confusion pairs**:
   - Black ↔ East Asian (distinct phenotypes)
   - White ↔ Black (distinct phenotypes)

### 3.3 Baseline Capabilities
The baseline model is expected to:
- Capture coarse-grained racial distinctions
- Struggle with ambiguous boundary cases
- Show varying confidence across different race groups
- Potentially exhibit calibration issues

---

## 4. System Limitations Identified

### 4.1 Data Limitations

1. **Label ambiguity**: Race labels are assigned by annotators based on perceived appearance, not self-identification. This introduces systematic noise.

2. **Single-label constraint**: The system assigns exactly one race label, but many individuals have mixed heritage.

3. **Image quality variation**: The dataset contains images of varying quality, which may affect model performance unevenly across groups.

4. **Demographic coverage**: While FairFace is more balanced than alternatives, it may still underrepresent certain subgroups within each race category.

### 4.2 Model Limitations

1. **Architecture simplicity**: ResNet18 is a relatively shallow network. More complex architectures may capture finer distinctions.

2. **No face-specific pretraining**: The model uses ImageNet pretraining, not face-specific features.

3. **Fixed input size**: Resizing to 224x224 may lose fine-grained facial details.

4. **No attention mechanisms**: The model processes the entire image uniformly without focusing on discriminative facial regions.

### 4.3 Evaluation Limitations

1. **Single split evaluation**: Results depend on the specific train/val split.

2. **Aggregate metrics**: Overall accuracy may mask significant per-class disparities.

3. **No temporal validation**: The model is not tested on data from different time periods.

---

## 5. Open Questions

### 5.1 About the Data

1. **Annotation consistency**: How consistent are race labels across annotators? What is the inter-annotator agreement?

2. **Subgroup representation**: Are all subgroups within each race category adequately represented?

3. **Image source bias**: Does the YFCC-100M source introduce systematic biases in image characteristics?

4. **Age/gender interaction**: Does model performance vary across age and gender subgroups within each race?

### 5.2 About the Task

1. **Label validity**: Is the 7-class taxonomy appropriate for all use cases? Should some classes be merged or split?

2. **Confidence interpretation**: Can model confidence be reliably used to identify uncertain predictions?

3. **Error asymmetry**: Are certain types of misclassification more problematic than others for downstream applications?

### 5.3 About Generalization

1. **Domain shift**: How will the model perform on images from different sources (e.g., different cameras, lighting conditions)?

2. **Demographic shift**: Will performance degrade on populations not well-represented in training data?

3. **Temporal stability**: Will the model remain accurate as image characteristics evolve over time?

---

## 6. Recommendations for Next Steps

Based on the baseline analysis, the following directions should be explored:

### 6.1 Data-Focused Improvements
- Analyze annotation quality and consistency
- Investigate subgroup performance disparities
- Consider data augmentation strategies

### 6.2 Model-Focused Improvements
- Experiment with deeper architectures
- Consider face-specific pretrained models
- Explore attention mechanisms

### 6.3 Evaluation-Focused Improvements
- Implement comprehensive slice-based evaluation
- Add calibration analysis
- Design stress tests for robustness

---

## 7. Conclusion

The baseline model provides a functional starting point for race classification on the FairFace dataset. However, the analysis reveals fundamental challenges inherent to the task:

1. **The task is inherently ambiguous** due to the fuzzy nature of race categories.

2. **Performance will vary across groups** due to phenotypic similarities between certain race pairs.

3. **Aggregate metrics are insufficient** for understanding system behavior; per-class and slice-based analysis is essential.

4. **Calibration and confidence** require careful analysis to ensure reliable uncertainty estimates.

The baseline serves its purpose as a reference point, but significant work remains to understand and improve the system's behavior across all demographic groups.

---

*Report generated as part of the CV Engineering course baseline project.*
*Last updated: [Date of training]*

# PROJECT PASSPORT: Race Classification System

## 1. System Input

### Data Type
The system accepts **digital images of human faces** as input. Each image must contain at least one clearly visible human face.

### Format Specifications
- **Image formats**: JPEG, PNG, WebP
- **Color space**: RGB (3 channels)
- **Resolution**: Minimum 64x64 pixels, recommended 224x224 pixels or higher
- **Face visibility**: At least 50% of facial features must be visible
- **Orientation**: Frontal or near-frontal face orientation (±45° from frontal)

### Input Constraints
- Single face per image (multi-face images require preprocessing)
- No heavy occlusions (masks, hands covering face)
- Adequate lighting conditions (not severely under/overexposed)
- Face must occupy at least 10% of the image area

---

## 2. System Output

### Output Definition
The system produces a **categorical race classification** from a predefined set of 7 race groups:

| Class ID | Race Category |
|----------|---------------|
| 0 | White |
| 1 | Black |
| 2 | Indian |
| 3 | East Asian |
| 4 | Southeast Asian |
| 5 | Middle Eastern |
| 6 | Latino |

### Output Format
- **Primary output**: Predicted class label (integer 0-6)
- **Secondary output**: Confidence scores (probability distribution over 7 classes)
- **Decision rule**: argmax over class probabilities with configurable threshold

### Output Interpretation
The output represents the system's classification of perceived racial appearance based on facial features. This is a **phenotypic classification** based on visual characteristics, not a genetic or self-identified racial category.

---

## 3. Application Context

### Intended Use Cases
1. **Demographic analysis** of image datasets for bias detection
2. **Dataset balancing** for training fair ML models
3. **Research applications** in social science and fairness studies
4. **Audit tools** for evaluating representation in media/advertising

### Deployment Scenarios
- Batch processing of image collections
- Integration into data pipeline for dataset curation
- Offline analysis (not real-time applications)

### User Profile
- Data scientists conducting fairness audits
- Researchers studying demographic representation
- ML engineers balancing training datasets

---

## 4. Error Criticality Analysis

### Critical Errors (High Impact)
1. **Systematic bias toward specific races**: Consistently misclassifying one race as another indicates model bias
2. **Confidence miscalibration**: High confidence on incorrect predictions undermines trust
3. **Failure on underrepresented groups**: Poor performance on minority classes defeats the purpose of fair classification

### Acceptable Errors (Lower Impact)
1. **Boundary cases**: Misclassification between visually similar categories (e.g., East Asian vs Southeast Asian)
2. **Mixed heritage**: Ambiguous classification for individuals with multi-racial backgrounds
3. **Low-confidence errors**: Incorrect predictions with appropriately low confidence scores

### Error Asymmetry
- **False positives** and **false negatives** have symmetric cost in this multi-class setting
- Per-class error rates must be monitored to ensure fairness across all race groups
- Worst-slice performance (lowest accuracy race group) is a critical metric

---

## 5. System Constraints

### Technical Constraints
- **Inference time**: < 100ms per image on GPU, < 500ms on CPU
- **Memory footprint**: Model must fit in < 2GB GPU memory
- **Batch processing**: Support for batch sizes up to 64 images

### Data Constraints
- Training data limited to FairFace dataset (108,501 images)
- No additional external data sources permitted for baseline
- Fixed train/validation/test splits from original dataset

### Ethical Constraints
- System must not be used for individual identification or profiling
- Results must be aggregated for statistical analysis only
- Deployment requires explicit consent and transparency about system purpose

### Performance Constraints
- Minimum overall accuracy: 70% (baseline target)
- Maximum accuracy gap between race groups: 15 percentage points
- Calibration error (ECE): < 0.15

---

## 6. Out of Scope

The following are explicitly **NOT** part of this system:

- Real-time video processing
- Face detection (assumes pre-cropped faces)
- Age or gender prediction (separate tasks)
- Individual identification or re-identification
- Genetic ancestry inference
- Self-identified race prediction

---

## 7. Success Criteria

The system is considered successful when:

1. Overall accuracy exceeds baseline threshold (70%)
2. Per-class accuracy variance is minimized (fairness)
3. Confidence scores are well-calibrated
4. System behavior is reproducible across runs
5. Error patterns are documented and understood

---

*Document Version: 1.0*
*Last Updated: 2024*
*Status: Initial Formalization*

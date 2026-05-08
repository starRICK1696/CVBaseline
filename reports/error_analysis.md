# Error Analysis Report

## 1. Overall Performance

- **Accuracy**: 0.6781
- **F1 Score (macro)**: 0.6726
- **Precision (macro)**: 0.6740
- **Recall (macro)**: 0.6724
- **Accuracy Gap**: 0.3120

## 2. Error Summary

- Total samples: 10954
- Correct predictions: 7428
- Incorrect predictions: 3526
- Error rate: 32.19%
- High confidence errors: 948
- Low confidence errors: 522
- Boundary cases: 1382

## 3. Confusion Patterns

Most common misclassifications:


### White
- Accuracy: 78.26%
- Confused with:
  - Latino: 240 (15.48%)
  - East Asian: 39 (2.52%)
  - Middle Eastern: 29 (1.87%)

### Black
- Accuracy: 67.74%
- Confused with:
  - Middle Eastern: 165 (10.88%)
  - Indian: 112 (7.39%)
  - Southeast Asian: 95 (6.27%)

### Indian
- Accuracy: 84.06%
- Confused with:
  - Middle Eastern: 87 (5.59%)
  - Black: 75 (4.82%)
  - Latino: 48 (3.08%)

### East Asian
- Accuracy: 71.94%
- Confused with:
  - Middle Eastern: 256 (12.28%)
  - Southeast Asian: 202 (9.69%)
  - White: 65 (3.12%)

### Southeast Asian
- Accuracy: 56.82%
- Confused with:
  - East Asian: 238 (19.69%)
  - Middle Eastern: 182 (15.05%)
  - Black: 71 (5.87%)

### Middle Eastern
- Accuracy: 52.87%
- Confused with:
  - East Asian: 230 (14.17%)
  - Black: 160 (9.86%)
  - Southeast Asian: 147 (9.06%)

### Latino
- Accuracy: 59.01%
- Confused with:
  - White: 360 (25.44%)
  - Middle Eastern: 98 (6.93%)
  - Black: 47 (3.32%)

## 4. Worst Slices

| Slice Type | Slice Name | Accuracy | Count |
|------------|------------|----------|-------|
| by_confidence | very_low | 0.2523 | 111 |
| by_confidence | low | 0.3703 | 1966 |
| by_race | Middle Eastern | 0.5287 | 1623 |
| by_confidence | medium | 0.5626 | 2874 |
| by_race | Southeast Asian | 0.5682 | 1209 |
| by_race | Latino | 0.5901 | 1415 |
| by_age | senior | 0.6551 | 1235 |
| by_gender | Male | 0.6714 | 5792 |
| by_age | adult | 0.6769 | 6983 |
| by_race | Black | 0.6774 | 1516 |

## 5. Calibration Analysis

- **ECE (Expected Calibration Error)**: 0.0449
- **MCE (Maximum Calibration Error)**: 0.0773
- **Average Confidence**: 0.7225
- **Average Accuracy**: 0.6781

**Note**: Model is overconfident (confidence > accuracy)

## 6. Per-Class Performance

| Class | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| White | 0.7826 | 0.7020 | 0.7826 | 0.7401 |
| Black | 0.6774 | 0.7248 | 0.6774 | 0.7003 |
| Indian | 0.8406 | 0.8294 | 0.8406 | 0.8350 |
| East Asian | 0.7194 | 0.7153 | 0.7194 | 0.7174 |
| Southeast Asian | 0.5682 | 0.5907 | 0.5682 | 0.5793 |
| Middle Eastern | 0.5287 | 0.5122 | 0.5287 | 0.5203 |
| Latino | 0.5901 | 0.6438 | 0.5901 | 0.6158 |

## 7. Key Findings

1. **Best performing class**: Indian (84.06%)
2. **Worst performing class**: Middle Eastern (52.87%)
3. **Accuracy gap**: 31.20% between best and worst classes
4. **High confidence errors**: 26.9% of errors are high confidence (>0.7)
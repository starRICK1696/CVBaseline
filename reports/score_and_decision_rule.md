# Score and Decision Rule Documentation

## 1. Score Function Definition

### 1.1 Model Output
The baseline model produces a **logit vector** $\mathbf{z} \in \mathbb{R}^7$ for each input image, where each component corresponds to one of the 7 race classes.

### 1.2 Score Transformation
The logits are transformed to probabilities using the **softmax function**:

$$
p_i = \frac{\exp(z_i)}{\sum_{j=1}^{7} \exp(z_j)}
$$

where $p_i$ is the probability assigned to class $i$.

### 1.3 Confidence Score
The **confidence score** is defined as the maximum probability:

$$
s(x) = \max_{i \in \{1, \ldots, 7\}} p_i(x)
$$

This score lies in the range $[\frac{1}{7}, 1]$, where:
- $s(x) = \frac{1}{7} \approx 0.143$ indicates maximum uncertainty (uniform distribution)
- $s(x) = 1$ indicates complete certainty

### 1.4 Score Interpretation
The confidence score represents the model's **self-assessed certainty** about its prediction. However, this score is not necessarily well-calibrated—a confidence of 0.8 does not guarantee 80% accuracy on samples with that confidence level.

---

## 2. Decision Rule

### 2.1 Primary Decision Rule
For multi-class classification, the decision rule is **argmax**:

$$
\hat{y}(x) = \arg\max_{i \in \{1, \ldots, 7\}} p_i(x)
$$

This rule selects the class with the highest predicted probability.

### 2.2 Default Threshold
In the baseline configuration, **no explicit threshold is applied**. The argmax rule always produces a prediction, regardless of confidence level.

The implicit threshold is $\tau = 0$ (any positive probability difference triggers a decision).

### 2.3 Threshold-Based Decision Rule
For applications requiring confidence filtering, a threshold-based rule can be applied:

$$
\hat{y}_\tau(x) = 
\begin{cases}
\arg\max_i p_i(x) & \text{if } s(x) \geq \tau \\
\text{REJECT} & \text{if } s(x) < \tau
\end{cases}
$$

where $\tau$ is the confidence threshold.

---

## 3. Operating Point Selection

### 3.1 Baseline Operating Point
The baseline uses $\tau = 0$ (no rejection), meaning:
- All inputs receive a classification
- No predictions are rejected due to low confidence
- Coverage = 100%

### 3.2 Rationale
This default was chosen because:
1. It provides a complete baseline for comparison
2. It maximizes coverage (all samples classified)
3. It establishes the full error distribution

### 3.3 Alternative Operating Points
For deployment, alternative thresholds may be considered:

| Threshold | Expected Effect |
|-----------|-----------------|
| τ = 0.3 | Reject very uncertain predictions |
| τ = 0.5 | Reject predictions below majority confidence |
| τ = 0.7 | Accept only high-confidence predictions |
| τ = 0.9 | Accept only very high-confidence predictions |

The optimal threshold depends on the cost structure of the application.

---

## 4. Multi-Class Considerations

### 4.1 One-vs-Rest Analysis
For detailed threshold analysis, each class can be treated as a binary classification problem:

$$
\hat{y}^{(k)}_\tau(x) = \mathbf{1}[p_k(x) \geq \tau]
$$

This allows computing class-specific precision-recall curves and optimal thresholds.

### 4.2 Class-Specific Thresholds
Different classes may benefit from different thresholds due to:
- Varying base rates in the data
- Different confusion patterns
- Asymmetric error costs

### 4.3 Calibration Considerations
The decision rule assumes that probability estimates are meaningful. If the model is miscalibrated:
- High confidence may not indicate high accuracy
- Threshold selection becomes unreliable
- Post-hoc calibration (e.g., temperature scaling) may be needed

---

## 5. Implementation Details

### 5.1 Code Reference
The decision rule is implemented in [`src/models/classifier.py`](../src/models/classifier.py):

```python
def predict(self, x: torch.Tensor) -> torch.Tensor:
    logits = self.forward(x)
    return torch.argmax(logits, dim=1)

def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
    logits = self.forward(x)
    return F.softmax(logits, dim=1)

def get_confidence(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = self.predict_proba(x)
    confidence, predictions = torch.max(probs, dim=1)
    return predictions, confidence
```

### 5.2 Threshold Analysis
Threshold sweep analysis is implemented in [`src/analyze_thresholds.py`](../src/analyze_thresholds.py), which computes metrics across a range of threshold values.

---

## 6. Summary

| Component | Specification |
|-----------|---------------|
| Raw output | Logits $\mathbf{z} \in \mathbb{R}^7$ |
| Score function | $s(x) = \max_i \text{softmax}(z_i)$ |
| Score range | $[0.143, 1.0]$ |
| Decision rule | $\hat{y} = \arg\max_i p_i$ |
| Default threshold | $\tau = 0$ (no rejection) |
| Threshold interpretation | Minimum confidence for acceptance |

The baseline operating point prioritizes complete coverage over selective accuracy. Threshold optimization should be performed based on application-specific requirements and error costs.

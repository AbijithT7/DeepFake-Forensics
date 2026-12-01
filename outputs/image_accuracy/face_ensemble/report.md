# External Dataset Evaluation (Production Image Verdict)

Images: 875

## Overall Metrics

| Evaluation Target | Strict Accuracy | Fake Recall (All Fakes) | Abstention Rate | Authentic FPR | Conclusive Accuracy |
|---|---:|---:|---:|---:|---:|
| **production_ensemble** | 60.46% | 53.70% (CI: [48.49, 58.63]) | 36.80% (CI: [33.49, 40.12]) | 3.92% (CI: [2.35, 5.69]) | 95.66% (CI: [93.85, 97.29]) |

## Face detection and classification

The detector found no face in 242 uploads. All detected faces failed quality checks in 63 more.

Of the 570 uploads with a usable face, 92.81% received the correct label, counting the 17 inconclusive results as misses.

### Fake Category: gen_7

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 10.00% | 90.00% |

### Fake Category: gen_8

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 5.00% | 95.00% |

### Fake Category: gen_1

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 5.00% | 95.00% |

### Fake Category: gen_2

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 15.00% | 85.00% |

### Fake Category: gen_3

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 25.00% | 75.00% |

### Fake Category: gen_4

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 5.00% | 95.00% |

### Fake Category: gen_6

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 40.00% | 60.00% |

### Fake Category: sd15_people

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 100.00% | 0.00% |

### Fake Category: midjourney_people

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 70.42% | 29.58% |

### Fake Category: paired_insight

| Evaluation Target | Fake Recall | Abstention Rate |
|---|---:|---:|
| **production_ensemble** | 75.63% | 21.01% |

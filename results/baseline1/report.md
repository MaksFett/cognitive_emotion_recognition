# Отчёт по чекпоинту `baseline1`

- Дата: 2026-12-21T00:00:33+03:00
- Модель: roberta-base
- Вес ошибки эмоций: 1.0
- Вес ошибки когнитивных оценок: 1.0
- Окно модели: 128 токенов

## Сводные метрики

| Выборка | N | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa | ROC-AUC macro | ECE | MAE | RMSE | R² | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 100 | 0.7000 | 0.7034 | 0.6959 | 0.6929 | 0.6500 | 0.9389 | 0.0514 | 0.1997 | 0.2479 | 0.4146 | 0.7467 | 0.6273 |
| test | 101 | 0.7327 | 0.7293 | 0.7213 | 0.7258 | 0.6882 | 0.9566 | 0.1149 | 0.1943 | 0.2377 | 0.4660 | 0.8130 | 0.6914 |

## Выборка `val`

- Средняя уверенность: 0.6634
- Уверенность на верных ответах: 0.7141
- Уверенность на ошибках: 0.5450
- Log loss: 0.8080
- MCC: 0.6525
- MAE когнитивных оценок при верной эмоции: 0.1878
- MAE когнитивных оценок при неверной эмоции: 0.2273

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7022 | 0.6200 | 0.8000 |
| f1_macro | 0.6904 | 0.6087 | 0.7783 |
| f1_weighted | 0.6951 | 0.6079 | 0.7898 |
| mae | 0.1997 | 0.1873 | 0.2130 |
| pearson_r | 0.7456 | 0.6759 | 0.8088 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.5385 | 0.5000 | 0.5185 | 14 |
| Disgust | 0.6667 | 0.7143 | 0.6897 | 14 |
| Fear | 0.8462 | 0.7857 | 0.8148 | 14 |
| Guilt | 0.6667 | 0.4000 | 0.5000 | 15 |
| Joy | 0.8235 | 1.0000 | 0.9032 | 14 |
| Sadness | 0.8571 | 0.8571 | 0.8571 | 14 |
| Shame | 0.5263 | 0.6667 | 0.5882 | 15 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.2346 | 0.2877 | 0.1824 | -0.0590 | 0.5943 | <0.0001 | 0.5677 | <0.0001 |
| Certainty | 0.2300 | 0.2714 | 0.2803 | -0.0452 | 0.6915 | <0.0001 | 0.7443 | <0.0001 |
| Effort | 0.1899 | 0.2226 | 0.5468 | 0.0126 | 0.8047 | <0.0001 | 0.8202 | <0.0001 |
| Pleasantness | 0.1681 | 0.1964 | 0.6285 | 0.0882 | 0.9168 | <0.0001 | 0.4533 | <0.0001 |
| Responsibility/Control | 0.1950 | 0.2604 | 0.4951 | -0.0167 | 0.7624 | <0.0001 | 0.6743 | <0.0001 |
| Situational Control | 0.1804 | 0.2370 | 0.3545 | -0.0307 | 0.7104 | <0.0001 | 0.5039 | <0.0001 |

## Выборка `test`

- Средняя уверенность: 0.6975
- Уверенность на верных ответах: 0.7495
- Уверенность на ошибках: 0.5552
- Log loss: 0.6934
- MCC: 0.6935
- MAE когнитивных оценок при верной эмоции: 0.1881
- MAE когнитивных оценок при неверной эмоции: 0.2113

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7323 | 0.6436 | 0.8121 |
| f1_macro | 0.7152 | 0.6281 | 0.7947 |
| f1_weighted | 0.7255 | 0.6336 | 0.8085 |
| mae | 0.1941 | 0.1836 | 0.2050 |
| pearson_r | 0.8107 | 0.7606 | 0.8575 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.5263 | 0.7143 | 0.6061 | 14 |
| Disgust | 0.7857 | 0.7857 | 0.7857 | 14 |
| Fear | 0.9231 | 0.8000 | 0.8571 | 15 |
| Guilt | 0.6667 | 0.2857 | 0.4000 | 14 |
| Joy | 0.9375 | 1.0000 | 0.9677 | 15 |
| Sadness | 0.8462 | 0.7333 | 0.7857 | 15 |
| Shame | 0.5500 | 0.7857 | 0.6471 | 14 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.2335 | 0.2817 | 0.2166 | -0.0704 | 0.6864 | <0.0001 | 0.5786 | <0.0001 |
| Certainty | 0.2196 | 0.2529 | 0.3978 | -0.0505 | 0.8492 | <0.0001 | 0.8617 | <0.0001 |
| Effort | 0.1827 | 0.2118 | 0.6057 | 0.0184 | 0.8740 | <0.0001 | 0.8701 | <0.0001 |
| Pleasantness | 0.1648 | 0.1866 | 0.6803 | 0.0861 | 0.9555 | <0.0001 | 0.5921 | <0.0001 |
| Responsibility/Control | 0.1826 | 0.2382 | 0.5569 | 0.0004 | 0.8140 | <0.0001 | 0.7660 | <0.0001 |
| Situational Control | 0.1825 | 0.2435 | 0.3389 | -0.0375 | 0.6988 | <0.0001 | 0.4797 | <0.0001 |

## Графики

- `figures/confusion_matrix_val.png`
- `figures/per_class_metrics_val.png`
- `figures/confidence_val.png`
- `figures/calibration_val.png`
- `figures/roc_val.png`
- `figures/appraisal_errors_val.png`
- `figures/appraisal_correlations_val.png`
- `figures/appraisal_scatter_val.png`
- `figures/appraisal_residuals_val.png`
- `figures/appraisal_distributions_val.png`
- `figures/appraisal_profiles_val.png`
- `figures/confusion_matrix_test.png`
- `figures/per_class_metrics_test.png`
- `figures/confidence_test.png`
- `figures/calibration_test.png`
- `figures/roc_test.png`
- `figures/appraisal_errors_test.png`
- `figures/appraisal_correlations_test.png`
- `figures/appraisal_scatter_test.png`
- `figures/appraisal_residuals_test.png`
- `figures/appraisal_distributions_test.png`
- `figures/appraisal_profiles_test.png`
- `figures/split_comparison.png`
- `figures/training_curves.png`

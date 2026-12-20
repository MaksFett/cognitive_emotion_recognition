# Отчёт по чекпоинту `baseline5`

- Дата: 2026-12-21T00:01:27+03:00
- Модель: roberta-base
- Вес ошибки эмоций: 1.0
- Вес ошибки когнитивных оценок: 5.0
- Окно модели: 128 токенов

## Сводные метрики

| Выборка | N | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa | ROC-AUC macro | ECE | MAE | RMSE | R² | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 100 | 0.7200 | 0.7218 | 0.7159 | 0.7143 | 0.6733 | 0.9312 | 0.1250 | 0.1337 | 0.2058 | 0.6008 | 0.7718 | 0.6946 |
| test | 101 | 0.8020 | 0.8000 | 0.8001 | 0.8022 | 0.7690 | 0.9600 | 0.0761 | 0.1123 | 0.1711 | 0.7237 | 0.8532 | 0.7843 |

## Выборка `val`

- Средняя уверенность: 0.8189
- Уверенность на верных ответах: 0.8550
- Уверенность на ошибках: 0.7261
- Log loss: 0.8951
- MCC: 0.6739
- MAE когнитивных оценок при верной эмоции: 0.0881
- MAE когнитивных оценок при неверной эмоции: 0.2512

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7216 | 0.6300 | 0.8100 |
| f1_macro | 0.7101 | 0.6222 | 0.7953 |
| f1_weighted | 0.7158 | 0.6238 | 0.8088 |
| mae | 0.1336 | 0.1145 | 0.1530 |
| pearson_r | 0.7714 | 0.6955 | 0.8438 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.5455 | 0.4286 | 0.4800 | 14 |
| Disgust | 0.7143 | 0.7143 | 0.7143 | 14 |
| Fear | 0.7857 | 0.7857 | 0.7857 | 14 |
| Guilt | 0.6429 | 0.6000 | 0.6207 | 15 |
| Joy | 0.9333 | 1.0000 | 0.9655 | 14 |
| Sadness | 0.7500 | 0.8571 | 0.8000 | 14 |
| Shame | 0.6250 | 0.6667 | 0.6452 | 15 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.1597 | 0.2492 | 0.3866 | -0.0049 | 0.6232 | <0.0001 | 0.6420 | <0.0001 |
| Certainty | 0.1529 | 0.2207 | 0.5241 | -0.0093 | 0.7247 | <0.0001 | 0.7323 | <0.0001 |
| Effort | 0.1283 | 0.1869 | 0.6807 | -0.0173 | 0.8274 | <0.0001 | 0.8397 | <0.0001 |
| Pleasantness | 0.0805 | 0.1178 | 0.8664 | 0.0306 | 0.9386 | <0.0001 | 0.6382 | <0.0001 |
| Responsibility/Control | 0.1476 | 0.2403 | 0.5703 | -0.0196 | 0.7574 | <0.0001 | 0.7157 | <0.0001 |
| Situational Control | 0.1335 | 0.1920 | 0.5766 | -0.0011 | 0.7594 | <0.0001 | 0.5999 | <0.0001 |

## Выборка `test`

- Средняя уверенность: 0.8447
- Уверенность на верных ответах: 0.8745
- Уверенность на ошибках: 0.7243
- Log loss: 0.6707
- MCC: 0.7696
- MAE когнитивных оценок при верной эмоции: 0.0811
- MAE когнитивных оценок при неверной эмоции: 0.2382

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.8015 | 0.7225 | 0.8812 |
| f1_macro | 0.7944 | 0.7072 | 0.8709 |
| f1_weighted | 0.8018 | 0.7175 | 0.8776 |
| mae | 0.1123 | 0.0973 | 0.1294 |
| pearson_r | 0.8510 | 0.7900 | 0.9052 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.7333 | 0.7857 | 0.7586 | 14 |
| Disgust | 0.7857 | 0.7857 | 0.7857 | 14 |
| Fear | 0.8667 | 0.8667 | 0.8667 | 15 |
| Guilt | 0.6250 | 0.7143 | 0.6667 | 14 |
| Joy | 0.9375 | 1.0000 | 0.9677 | 15 |
| Sadness | 0.8462 | 0.7333 | 0.7857 | 15 |
| Shame | 0.8333 | 0.7143 | 0.7692 | 14 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.1412 | 0.2183 | 0.5296 | -0.0093 | 0.7287 | <0.0001 | 0.6964 | <0.0001 |
| Certainty | 0.1134 | 0.1575 | 0.7664 | -0.0156 | 0.8830 | <0.0001 | 0.8650 | <0.0001 |
| Effort | 0.1152 | 0.1565 | 0.7848 | -0.0012 | 0.8941 | <0.0001 | 0.8864 | <0.0001 |
| Pleasantness | 0.0773 | 0.1110 | 0.8868 | 0.0305 | 0.9513 | <0.0001 | 0.7141 | <0.0001 |
| Responsibility/Control | 0.1130 | 0.1845 | 0.7340 | 0.0002 | 0.8591 | <0.0001 | 0.8448 | <0.0001 |
| Situational Control | 0.1132 | 0.1796 | 0.6406 | -0.0166 | 0.8032 | <0.0001 | 0.6993 | <0.0001 |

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

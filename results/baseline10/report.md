# Отчёт по чекпоинту `baseline10`

- Дата: 2026-12-21T00:01:00+03:00
- Модель: roberta-base
- Вес ошибки эмоций: 1.0
- Вес ошибки когнитивных оценок: 10.0
- Окно модели: 128 токенов

## Сводные метрики

| Выборка | N | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa | ROC-AUC macro | ECE | MAE | RMSE | R² | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 100 | 0.7100 | 0.7109 | 0.7090 | 0.7070 | 0.6614 | 0.9369 | 0.1250 | 0.1606 | 0.2201 | 0.5446 | 0.7577 | 0.6682 |
| test | 101 | 0.7129 | 0.7102 | 0.7081 | 0.7111 | 0.6650 | 0.9577 | 0.1368 | 0.1502 | 0.1998 | 0.6239 | 0.8211 | 0.7266 |

## Выборка `val`

- Средняя уверенность: 0.5861
- Уверенность на верных ответах: 0.6314
- Уверенность на ошибках: 0.4752
- Log loss: 0.9069
- MCC: 0.6632
- MAE когнитивных оценок при верной эмоции: 0.1288
- MAE когнитивных оценок при неверной эмоции: 0.2384

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7129 | 0.6200 | 0.8000 |
| f1_macro | 0.7046 | 0.6145 | 0.7946 |
| f1_weighted | 0.7096 | 0.6172 | 0.8005 |
| mae | 0.1604 | 0.1444 | 0.1772 |
| pearson_r | 0.7571 | 0.6853 | 0.8234 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.7273 | 0.5714 | 0.6400 | 14 |
| Disgust | 0.7500 | 0.6429 | 0.6923 | 14 |
| Fear | 0.7500 | 0.6429 | 0.6923 | 14 |
| Guilt | 0.6000 | 0.8000 | 0.6857 | 15 |
| Joy | 0.8750 | 1.0000 | 0.9333 | 14 |
| Sadness | 0.7857 | 0.7857 | 0.7857 | 14 |
| Shame | 0.5333 | 0.5333 | 0.5333 | 15 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.1943 | 0.2598 | 0.3337 | -0.0054 | 0.6260 | <0.0001 | 0.6159 | <0.0001 |
| Certainty | 0.1855 | 0.2299 | 0.4834 | -0.0187 | 0.7446 | <0.0001 | 0.7414 | <0.0001 |
| Effort | 0.1589 | 0.2088 | 0.6013 | -0.0063 | 0.7793 | <0.0001 | 0.8078 | <0.0001 |
| Pleasantness | 0.1009 | 0.1425 | 0.8046 | 0.0419 | 0.9160 | <0.0001 | 0.5666 | <0.0001 |
| Responsibility/Control | 0.1654 | 0.2570 | 0.5083 | 0.0369 | 0.7200 | <0.0001 | 0.6848 | <0.0001 |
| Situational Control | 0.1583 | 0.2009 | 0.5363 | -0.0214 | 0.7600 | <0.0001 | 0.5926 | <0.0001 |

## Выборка `test`

- Средняя уверенность: 0.6211
- Уверенность на верных ответах: 0.6707
- Уверенность на ошибках: 0.4979
- Log loss: 0.7928
- MCC: 0.6708
- MAE когнитивных оценок при верной эмоции: 0.1265
- MAE когнитивных оценок при неверной эмоции: 0.2090

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7110 | 0.6238 | 0.7921 |
| f1_macro | 0.6989 | 0.6131 | 0.7840 |
| f1_weighted | 0.7085 | 0.6178 | 0.7933 |
| mae | 0.1502 | 0.1368 | 0.1635 |
| pearson_r | 0.8185 | 0.7669 | 0.8671 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.6250 | 0.7143 | 0.6667 | 14 |
| Disgust | 0.8182 | 0.6429 | 0.7200 | 14 |
| Fear | 0.8000 | 0.8000 | 0.8000 | 15 |
| Guilt | 0.4783 | 0.7857 | 0.5946 | 14 |
| Joy | 0.8824 | 1.0000 | 0.9375 | 15 |
| Sadness | 0.8182 | 0.6000 | 0.6923 | 15 |
| Shame | 0.7500 | 0.4286 | 0.5455 | 14 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.1899 | 0.2467 | 0.3993 | -0.0190 | 0.6859 | <0.0001 | 0.5972 | <0.0001 |
| Certainty | 0.1648 | 0.1996 | 0.6249 | -0.0222 | 0.8524 | <0.0001 | 0.8516 | <0.0001 |
| Effort | 0.1536 | 0.1948 | 0.6664 | 0.0046 | 0.8306 | <0.0001 | 0.8454 | <0.0001 |
| Pleasantness | 0.1020 | 0.1343 | 0.8343 | 0.0408 | 0.9412 | <0.0001 | 0.5812 | <0.0001 |
| Responsibility/Control | 0.1466 | 0.2063 | 0.6674 | 0.0540 | 0.8392 | <0.0001 | 0.8478 | <0.0001 |
| Situational Control | 0.1443 | 0.2006 | 0.5513 | -0.0386 | 0.7775 | <0.0001 | 0.6366 | <0.0001 |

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

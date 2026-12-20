# Отчёт по чекпоинту `baseline05`

- Дата: 2026-12-21T00:00:06+03:00
- Модель: roberta-base
- Вес ошибки эмоций: 1.0
- Вес ошибки когнитивных оценок: 0.5
- Окно модели: 128 токенов

## Сводные метрики

| Выборка | N | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Kappa | ROC-AUC macro | ECE | MAE | RMSE | R² | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 100 | 0.7200 | 0.7218 | 0.7141 | 0.7121 | 0.6732 | 0.9317 | 0.1371 | 0.1838 | 0.2358 | 0.4764 | 0.7387 | 0.6234 |
| test | 101 | 0.7327 | 0.7299 | 0.7308 | 0.7346 | 0.6882 | 0.9449 | 0.0992 | 0.1713 | 0.2150 | 0.5689 | 0.8207 | 0.7007 |

## Выборка `val`

- Средняя уверенность: 0.7792
- Уверенность на верных ответах: 0.8037
- Уверенность на ошибках: 0.7160
- Log loss: 0.9550
- MCC: 0.6765
- MAE когнитивных оценок при верной эмоции: 0.1529
- MAE когнитивных оценок при неверной эмоции: 0.2634

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7209 | 0.6300 | 0.8100 |
| f1_macro | 0.7072 | 0.6171 | 0.7977 |
| f1_weighted | 0.7126 | 0.6210 | 0.8067 |
| mae | 0.1837 | 0.1676 | 0.2011 |
| pearson_r | 0.7385 | 0.6592 | 0.8106 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.8571 | 0.4286 | 0.5714 | 14 |
| Disgust | 0.6667 | 0.7143 | 0.6897 | 14 |
| Fear | 0.8333 | 0.7143 | 0.7692 | 14 |
| Guilt | 0.6429 | 0.6000 | 0.6207 | 15 |
| Joy | 0.7778 | 1.0000 | 0.8750 | 14 |
| Sadness | 0.8125 | 0.9286 | 0.8667 | 14 |
| Shame | 0.5556 | 0.6667 | 0.6061 | 15 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.2119 | 0.2734 | 0.2619 | -0.0490 | 0.5411 | <0.0001 | 0.4854 | <0.0001 |
| Certainty | 0.1951 | 0.2410 | 0.4324 | -0.0169 | 0.7233 | <0.0001 | 0.7202 | <0.0001 |
| Effort | 0.1742 | 0.2224 | 0.5477 | -0.0382 | 0.7933 | <0.0001 | 0.7907 | <0.0001 |
| Pleasantness | 0.1744 | 0.2066 | 0.5889 | 0.1247 | 0.8873 | <0.0001 | 0.5970 | <0.0001 |
| Responsibility/Control | 0.1981 | 0.2616 | 0.4906 | 0.0365 | 0.7302 | <0.0001 | 0.6169 | <0.0001 |
| Situational Control | 0.1493 | 0.2008 | 0.5369 | 0.0152 | 0.7571 | <0.0001 | 0.5301 | <0.0001 |

## Выборка `test`

- Средняя уверенность: 0.8047
- Уверенность на верных ответах: 0.8392
- Уверенность на ошибках: 0.7101
- Log loss: 0.7868
- MCC: 0.6905
- MAE когнитивных оценок при верной эмоции: 0.1523
- MAE когнитивных оценок при неверной эмоции: 0.2233

### Бутстрэп 95% доверительные интервалы

| Метрика | Среднее | Нижняя граница | Верхняя граница |
|---|---:|---:|---:|
| accuracy | 0.7326 | 0.6436 | 0.8218 |
| f1_macro | 0.7245 | 0.6350 | 0.8052 |
| f1_weighted | 0.7341 | 0.6421 | 0.8204 |
| mae | 0.1713 | 0.1588 | 0.1849 |
| pearson_r | 0.8185 | 0.7611 | 0.8675 |

### Классификация по эмоциям

| Эмоция | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Anger | 0.6667 | 0.5714 | 0.6154 | 14 |
| Disgust | 0.7500 | 0.8571 | 0.8000 | 14 |
| Fear | 0.9167 | 0.7333 | 0.8148 | 15 |
| Guilt | 0.5000 | 0.7143 | 0.5882 | 14 |
| Joy | 1.0000 | 1.0000 | 1.0000 | 15 |
| Sadness | 0.7857 | 0.7333 | 0.7586 | 15 |
| Shame | 0.5833 | 0.5000 | 0.5385 | 14 |

### Когнитивные оценки

| Оценка | MAE | RMSE | R² | Bias | Pearson r | p | Spearman ρ | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention | 0.2006 | 0.2540 | 0.3633 | -0.0640 | 0.6668 | <0.0001 | 0.5631 | <0.0001 |
| Certainty | 0.1732 | 0.2084 | 0.5913 | -0.0208 | 0.8619 | <0.0001 | 0.8648 | <0.0001 |
| Effort | 0.1683 | 0.2141 | 0.5971 | -0.0178 | 0.8355 | <0.0001 | 0.8182 | <0.0001 |
| Pleasantness | 0.1616 | 0.1752 | 0.7181 | 0.1062 | 0.9681 | <0.0001 | 0.6034 | <0.0001 |
| Responsibility/Control | 0.1834 | 0.2313 | 0.5820 | 0.0494 | 0.8164 | <0.0001 | 0.7368 | <0.0001 |
| Situational Control | 0.1406 | 0.1984 | 0.5613 | -0.0033 | 0.7756 | <0.0001 | 0.6177 | <0.0001 |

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

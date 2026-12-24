# ML Production Pipeline — учебный проект

Полный цикл: обучение модели → мониторинг data drift → переобучение → API → MLflow → A/B тест.

## Установка

```bash
pip install -r requirements.txt
```

## Этап 0: данные и базовая модель

```bash
# обучение baseline-модели + сохранение reference/current данных и метрик
python scripts/train_model.py --mode baseline

# имитация data drift (сдвиг средних feature_1/feature_2 на 1.5 стандартного отклонения)
python scripts/simulate_drift.py --shift-std 1.5

# переобучение на дрейфнувших данных (baseline-артефакты не перезаписываются)
python scripts/train_model.py --mode retrain --input data/current/current_data.csv
```

## Структура

```text
scripts/train_model.py      генерация данных, baseline, retrain
scripts/simulate_drift.py   имитация data drift + графики сравнения
data/reference/             обучающая выборка (эталон для мониторинга дрейфа)
data/current/               current_data_original.csv — исходный тест (не перезаписывается)
                            current_data.csv — дрейфнувшая копия
models/                     baseline_model.joblib, retrained_model.joblib
reports/                    baseline_metrics.json, retrain_metrics.json, drift_comparison.png
docs/evidence/              скриншоты для презентации
notes.md                    журнал решения задач (контекст проекта)
```

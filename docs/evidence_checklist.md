# Перечень скриншотов для презентации

Все скриншоты делает пользователь (VS Code / терминал). Файлы сохранять в `docs/evidence/`.

| # | Имя файла | Что должно быть на скриншоте | Как получить |
|---|-----------|-----------------------------|--------------|
| 1 | `01_project_structure.png` | дерево проекта в VS Code: `scripts/`, `data/`, `models/`, `reports/`, `docs/` | раскрыть папки в Exploration |
| 2 | `02_baseline_training.png` | вывод `python scripts/train_model.py --mode baseline`: размеры выборок и accuracy/precision/recall/f1 | запуск baseline |
| 3 | `03_baseline_artifacts.png` | созданные файлы `data/reference/reference_data.csv`, `data/current/current_data_original.csv`, `models/baseline_model.joblib`, `reports/baseline_metrics.json` (открытый JSON с метриками) | Проводник VS Code + открытый JSON |
| 4 | `04_drift_simulation.png` | вывод `python scripts/simulate_drift.py --shift-std 1.5`: таблица mean/std до и после сдвига, сила сдвига, «target unchanged» | запуск имитации дрейфа |
| 5 | `05_drift_visualization.png` | `reports/drift_comparison.png` — наложение эталонного, исходного и дрейфнувшего распределений `feature_1`, `feature_2` | открыть PNG в VS Code |
| 6 | `06_retraining.png` | вывод `python scripts/train_model.py --mode retrain --input data/current/current_data.csv` + `models/retrained_model.joblib`, `reports/retrain_metrics.json` | запуск retrain |

Дополнительно (по желанию): diff-скриншот `current_data_original.csv` и `current_data.csv`
для подтверждения, что исходный тестовый сплит не изменяется.

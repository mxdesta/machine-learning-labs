# Исследование алгоритмов машинного обучения

Пять лабораторных работ на Python: KNN, логистическая/линейная регрессия, дерево, случайный лес, градиентный бустинг. Для каждой задачи сравниваются четыре версии: sklearn baseline, sklearn improved, custom baseline, custom improved.

## Датасеты
- [Contraceptive Method Choice](https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice) — классификация метода контрацепции; исторические данные, не предназначены для принятия решений о конкретных людях.
- [QSAR Fish Bioconcentration Factor](https://archive.ics.uci.edu/dataset/511/qsar+fish+bioconcentration+factor+bcf) — прогноз показателя биоаккумуляции химикатов.

## Запуск
```bash
python -m pip install -r requirements.txt
jupyter notebook
```
Запустите ноутбуки 01–05 по очереди (Run All), затем 06_comparison. Для загрузки данных требуется интернет. CSV результатов создаются автоматически. `models.py` содержит реализации на NumPy, `common.py` — общие эксперименты. Разбиение 80/20, seed 42; три фолда CV, тест не участвует в выборе параметров. Метрики: accuracy, macro-F1, MAE, RMSE, R².

Собственный бустинг использует градиенты softmax и деревья регрессии, а не точное воспроизведение оптимизации листьев sklearn. Результаты могут отличаться. 

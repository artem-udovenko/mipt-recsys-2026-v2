# mipt-recsys-2026-v2
## Удовенко Артём, Б05-322

Домашнее задание 2 по рекомендательным системам: рекомендательный пайплайн на данных Дзена.

Данные и подготовка - [hw2/DATA.md](hw2/DATA.md).

## Структура hw2
- experiments.ipynb - данные, протокол, оценка релевантности и аттрактивности, итоговая таблица, выводы
- models/:
  - data.py - загрузка, подвыборка, разбиение
  - i2i.py - i2i-списки: ALS и Personalized PageRank
  - features.py - признаки пар
  - relevance.py - авторазметка (TF-IDF, e5) и модель релевантности
  - attractiveness.py - примеры и модель аттрактивности
  - ranker.py - пользовательские кандидаты и финальный ранкер CatBoost
  - metrics.py - NDCG, Recall

## Запуск
```bash
cd hw2
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace experiments.ipynb
```

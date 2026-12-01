# ml_project

**Датасет:** [Airlines Delay](https://www.kaggle.com/datasets/jimschacko/airlines-dataset-to-predict-a-delay) (Kaggle)
**Задача:** бинарная классификация - предсказать, задержится ли рейс.

## Этап 2. Аудит и подготовка данных

[Ссылка на Colab](https://colab.research.google.com/drive/1LPxtzrUfDYAAf6K2c7EnIxYCTWsMcWtv?usp=sharing)

Файл `ml_proj_part_2.ipynb`: проверка типов, пропусков, дубликатов, диапазонов, согласованности и баланса классов, профиль качества и предобработка данных.

## Этап 3. Анализ данных и масштабирование

Файл `ml_proj_part_3.ipynb`: очистка данных, проверка трёх гипотез о задержках на отложенной выборке, выбросы по IQR, сравнение StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler и логарифма на признаке Length.

После разделения на train и test (80/20) обработаны все остальные столбцы: `id` и `Flight` удалены, `Time` масштабирован StandardScaler, `Airline` и `DayOfWeek` закодированы One-Hot, аэропорты - частотным кодированием.

## Этап 4. Валидация, модель и эксперименты

[Открыть в Colab](https://colab.research.google.com/github/Hazimit/ml_project/blob/main/ml_proj_part_4.ipynb)

Файл `ml_proj_part_4.ipynb`: основная метрика ROC-AUC, дополнительная F1. Baseline - самый частый класс. Обучены логистическая регрессия, случайный лес и градиентный бустинг, у каждой модели по 3 значения гиперпараметра. Оценка на валидационной части и на кросс-валидации (5 фолдов), графики зависимости метрик от гиперпараметров, итоговая таблица. Лучшая модель обучена на всём train и проверена на test, построена матрица ошибок и сделан анализ ошибок. Везде `random_state = 42`.

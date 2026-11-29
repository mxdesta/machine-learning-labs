"""Общие функции для обучения и оценки моделей."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from ucimlrepo import fetch_ucirepo

from models import KNN, Boost, Forest, Linear, Tree

SEED = 42


def load_data(c):
    """Загрузка и подготовка датасета."""

    if c:
        # Датасет для классификации
        dataset = fetch_ucirepo(id=30)

        X = dataset.data.features.apply(pd.to_numeric)
        y = dataset.data.targets.iloc[:, 0]

    else:
        # Датасет для регрессии
        path = Path(__file__).resolve().parent
        path = path / "data" / "QSAR_BCF_Kow.csv"

        data = pd.read_csv(path, sep=None, engine="python")
        data.columns = data.columns.astype(str).str.strip()

        # Находим столбец с целевой переменной
        target = None

        for column in data.columns:
            if "bcf" in column.lower():
                target = column
                break

        if target is None:
            raise ValueError("Столбец BCF не найден")

        y = pd.to_numeric(data[target], errors="coerce")
        X = data.drop(columns=[target])

        # Удаляем идентификаторы и текстовые признаки
        columns_to_drop = []
        excluded_names = ["cas", "smiles", "name", "bcf", "id"]

        for column in X.columns:
            for name in excluded_names:
                if name in column.lower():
                    columns_to_drop.append(column)
                    break

        X = X.drop(columns=columns_to_drop)
        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.dropna(axis=1, how="all")

    # Удаляем дубликаты и строки без целевой переменной
    data = X.copy()
    data["target"] = y

    data = data.dropna(subset=["target"])
    data = data.drop_duplicates()
    data = data.reset_index(drop=True)

    X = data.drop(columns=["target"])
    y = data["target"]

    return X, y


def split(c):
    """Разделение данных на обучающую и тестовую выборки."""

    X, y = load_data(c)

    if c:
        stratify = y
    else:
        stratify = None

    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=stratify)


def config(lab, c):
    """Выбор библиотечной модели и параметров для обучения."""

    # Лабораторная работа 1 — KNN
    if lab == 1:
        if c:
            model = KNeighborsClassifier()
        else:
            model = KNeighborsRegressor()

        params = {"n_neighbors": [3, 5, 11], "weights": ["uniform", "distance"]}

    # Лабораторная работа 2 — линейные модели
    elif lab == 2:
        if c:
            model = LogisticRegression(max_iter=3000)

            params = {"C": [0.1, 1, 10]}
        else:
            model = LinearRegression()
            params = {}

    # Лабораторная работа 3 — решающее дерево
    elif lab == 3:
        if c:
            model = DecisionTreeClassifier(random_state=SEED)
        else:
            model = DecisionTreeRegressor(random_state=SEED)

        params = {"max_depth": [3, 6, None], "min_samples_leaf": [1, 4]}

    # Лабораторная работа 4 — случайный лес
    elif lab == 4:
        if c:
            model = RandomForestClassifier(n_estimators=30, random_state=SEED, n_jobs=1)
        else:
            model = RandomForestRegressor(n_estimators=30, random_state=SEED, n_jobs=1)

        params = {
            "max_depth": [4, 8, None],
            "min_samples_leaf": [1, 4],
            "max_features": ["sqrt", 1.0],
        }

    # Лабораторная работа 5 — градиентный бустинг
    elif lab == 5:
        if c:
            model = GradientBoostingClassifier(n_estimators=30, random_state=SEED)
        else:
            model = GradientBoostingRegressor(n_estimators=30, random_state=SEED)

        params = {
            "max_depth": [2, 3],
            "learning_rate": [0.05, 0.1, 0.2],
            "min_samples_leaf": [1, 4],
        }

    else:
        raise ValueError("Неизвестный номер лабораторной работы")

    return model, params


def pipe(model, scale=False):
    """Подготовка данных перед обучением модели."""

    if scale:
        scaler = StandardScaler()
    else:
        scaler = "passthrough"

    pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", scaler),
            ("model", model),
        ]
    )

    return pipeline


def custom(lab, c, p):
    """Создание модели собственной реализации."""

    if lab == 1:
        neighbors = p.get("n_neighbors", 5)
        use_weights = p.get("weights") == "distance"

        model = KNN(c, neighbors, use_weights)

    elif lab == 2:
        if c:
            alpha = 1 / p.get("C", 1)
        else:
            alpha = p.get("alpha", 0)

        model = Linear(c, alpha)

    elif lab == 3:
        max_depth = p.get("max_depth")
        min_samples_leaf = p.get("min_samples_leaf", 1)

        model = Tree(c, max_depth, min_samples_leaf)

    elif lab == 4:
        max_depth = p.get("max_depth")
        min_samples_leaf = p.get("min_samples_leaf", 1)

        default_features = "sqrt" if c else 1.0
        max_features = p.get("max_features", default_features)

        if max_features == "sqrt":
            features = "sqrt"
        else:
            features = -1

        model = Forest(c, 30, max_depth, min_samples_leaf, features)

    elif lab == 5:
        max_depth = p.get("max_depth", 3)
        learning_rate = p.get("learning_rate", 0.1)
        min_samples_leaf = p.get("min_samples_leaf", 1)

        model = Boost(c, 30, max_depth, learning_rate, min_samples_leaf)

    else:
        raise ValueError("Неизвестный номер лабораторной работы")

    return model


def metrics(c, y, predictions):
    """Расчёт метрик качества модели."""

    if c:
        scores = {
            "accuracy": accuracy_score(y, predictions),
            "f1_macro": f1_score(y, predictions, average="macro", zero_division=0),
        }
    else:
        scores = {
            "mae": mean_absolute_error(y, predictions),
            "rmse": np.sqrt(mean_squared_error(y, predictions)),
            "r2": r2_score(y, predictions),
        }

    return scores


def run(lab, c, parts):
    """Обучение и сравнение четырёх вариантов модели."""

    X_train, X_test, y_train, y_test = parts

    model, params = config(lab, c)

    # Выбираем способ кросс-валидации и метрику
    if c:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

        scoring = "f1_macro"
        task = "classification"

    else:
        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)

        scoring = "neg_root_mean_squared_error"
        task = "regression"

    # Обучаем базовую библиотечную модель
    baseline = pipe(model)
    baseline.fit(X_train, y_train)

    # Параметры для поиска улучшенной модели
    search_params = {"scale": ["passthrough", StandardScaler()]}

    for name, values in params.items():
        search_params["model__" + name] = values

    search_grid = [search_params]

    # Для линейной регрессии также проверяем регуляризацию
    if lab == 2 and not c:
        search_grid.append(
            {
                "scale": ["passthrough", StandardScaler()],
                "model": [Ridge()],
                "model__alpha": [0.1, 1, 10],
            }
        )

    # Подбираем параметры на обучающей выборке
    search = GridSearchCV(
        estimator=pipe(model),
        param_grid=search_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        refit=True,
    )

    search.fit(X_train, y_train)

    # Сохраняем результаты подбора параметров
    trials = pd.DataFrame(search.cv_results_)

    trials = trials[["params", "mean_test_score", "rank_test_score"]]

    trials = trials.sort_values("rank_test_score")

    results = []

    def record(name, predictions):
        result = {"lab": lab, "task": task, "version": name}

        result.update(metrics(c, y_test, predictions))
        results.append(result)

    # Оцениваем базовую библиотечную модель
    predictions = baseline.predict(X_test)
    record("sklearn baseline", predictions)

    # Оцениваем улучшенную библиотечную модель
    predictions = search.predict(X_test)
    record("sklearn improved", predictions)

    # Получаем лучшие параметры для собственной модели
    best_params = {}

    for name, value in search.best_params_.items():
        if name.startswith("model__"):
            param_name = name.removeprefix("model__")
            best_params[param_name] = value

    # Варианты собственной реализации
    variants = [
        ("custom baseline", baseline, {}),
        ("custom improved", search.best_estimator_, best_params),
    ]

    for name, pipeline, model_params in variants:
        # Используем ту же подготовку данных,
        # что и у библиотечной модели
        preprocessing = pipeline[:-1]

        train_data = preprocessing.transform(X_train)
        test_data = preprocessing.transform(X_test)

        custom_model = custom(lab, c, model_params)

        # Если используются все признаки, указываем их количество
        if lab == 4 and custom_model.features == -1:
            custom_model.features = train_data.shape[1]

        custom_model.fit(train_data, y_train)

        predictions = custom_model.predict(test_data)
        record(name, predictions)

    return pd.DataFrame(results), trials, search.best_params_

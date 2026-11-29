"""Собственные реализации алгоритмов машинного обучения."""

import numpy as np


# Лабораторная работа 1. Метод ближайших соседей
class KNN:
    def __init__(self, classification, k=5, weighted=False):
        self.classification = classification
        self.k = k
        self.weighted = weighted

    def fit(self, X, y):
        # Запоминаем обучающую выборку
        self.X_train = np.asarray(X)
        self.y_train = np.asarray(y).ravel()

        return self

    def predict(self, X):
        predictions = []

        for sample in X:
            # Вычисляем расстояния до обучающих объектов
            distances = np.linalg.norm(self.X_train - sample, axis=1)

            # Находим ближайших соседей
            neighbors = np.argsort(distances)[: self.k]
            neighbor_values = self.y_train[neighbors]

            # Определяем веса соседей
            if self.weighted:
                weights = 1 / (distances[neighbors] + 1e-9)
            else:
                weights = np.ones(len(neighbors))

            if self.classification:
                # Выбираем класс по результатам голосования
                votes = np.bincount(neighbor_values.astype(int), weights=weights)

                prediction = votes.argmax()

            else:
                # Вычисляем среднее значение соседей
                prediction = np.average(neighbor_values, weights=weights)

            predictions.append(prediction)

        return np.array(predictions)


# Лабораторная работа 2. Линейная и логистическая регрессия
class Linear:
    def __init__(self, classification, l2=0):
        self.classification = classification
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        # Добавляем столбец для свободного коэффициента
        X = np.column_stack((np.ones(len(X)), X))

        if not self.classification:
            # Линейная регрессия с L2-регуляризацией
            identity = np.eye(X.shape[1])

            # Свободный коэффициент не регуляризуем
            identity[0, 0] = 0

            matrix = X.T @ X + self.l2 * identity

            self.w = np.linalg.pinv(matrix) @ X.T @ y

        else:
            # Преобразуем метки классов в one-hot представление
            classes_count = int(y.max()) + 1
            targets = np.eye(classes_count)[y.astype(int)]

            # Начальные значения весов
            self.w = np.zeros((X.shape[1], classes_count))

            # Определяем скорость обучения
            learning_rate = 1 / (np.linalg.norm(X, 2) ** 2 / len(X) + self.l2 + 1e-9)

            # Обучаем модель градиентным спуском
            for _ in range(2000):
                probabilities = self.proba(X)

                regularization = self.w.copy()
                regularization[0] = 0

                gradient = X.T @ (probabilities - targets) / len(X)

                gradient += self.l2 * regularization / len(X)

                self.w -= learning_rate * gradient

        return self

    def proba(self, X):
        # Вычисляем вероятности классов через softmax
        scores = X @ self.w

        scores -= scores.max(axis=1, keepdims=True)

        exponentials = np.exp(scores)

        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)

        return probabilities

    def predict(self, X):
        X = np.asarray(X)
        X = np.column_stack((np.ones(len(X)), X))

        if self.classification:
            probabilities = self.proba(X)
            return probabilities.argmax(axis=1)

        return X @ self.w


# Лабораторная работа 3. Решающее дерево
class Tree:
    def __init__(self, classification, depth=None, leaf=1, features=None, seed=42):
        self.classification = classification
        self.depth = depth
        self.leaf = leaf
        self.features = features
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        self.rng = np.random.default_rng(self.seed)

        # Начинаем построение дерева с корневого узла
        self.root = self.grow(X, y, 0)

        return self

    def loss(self, y):
        """Вычисление неоднородности узла."""

        if self.classification:
            # Критерий Джини
            probabilities = np.bincount(y.astype(int)) / len(y)

            gini = 1 - np.sum(probabilities**2)

            return len(y) * gini

        # Сумма квадратов отклонений для регрессии
        return np.sum((y - y.mean()) ** 2)

    def grow(self, X, y, current_depth):
        """Рекурсивное построение дерева."""

        # Определяем значение текущего узла
        if self.classification:
            value = np.bincount(y.astype(int)).argmax()
        else:
            value = y.mean()

        current_loss = self.loss(y)

        # Проверяем условия остановки
        if current_loss < 1e-12:
            return value

        if len(y) < 2 * self.leaf:
            return value

        if self.depth is not None:
            if current_depth >= self.depth:
                return value

        best_loss = current_loss
        best_split = None

        # Выбираем признаки для поиска разбиения
        if self.features:
            columns = self.rng.choice(X.shape[1], self.features, replace=False)
        else:
            columns = range(X.shape[1])

        # Перебираем признаки
        for column in columns:
            order = np.argsort(X[:, column])

            sorted_values = X[order, column]
            sorted_targets = y[order]

            samples_count = len(y)
            positions = np.arange(1, samples_count)

            # Проверяем допустимые позиции разбиения
            valid = (
                (sorted_values[:-1] < sorted_values[1:])
                & (positions >= self.leaf)
                & (samples_count - positions >= self.leaf)
            )

            if not valid.any():
                continue

            if self.classification:
                # Количество объектов каждого класса
                classes_count = int(y.max()) + 1

                encoded_targets = np.eye(classes_count)[sorted_targets.astype(int)]

                left_counts = np.cumsum(encoded_targets, axis=0)[:-1]

                total_counts = encoded_targets.sum(axis=0)
                right_counts = total_counts - left_counts

                # Критерий Джини для двух дочерних узлов
                left_loss = (left_counts**2).sum(axis=1) / positions

                right_loss = (right_counts**2).sum(axis=1) / (samples_count - positions)

                losses = samples_count - left_loss - right_loss

            else:
                # Ошибка разбиения для регрессии
                left_sums = np.cumsum(sorted_targets)[:-1]
                total_sum = sorted_targets.sum()

                right_sums = total_sum - left_sums

                left_loss = left_sums**2 / positions

                right_loss = right_sums**2 / (samples_count - positions)

                total_squares = np.sum(sorted_targets**2)

                losses = total_squares - left_loss - right_loss

            # Исключаем недопустимые разбиения
            losses[~valid] = np.inf

            best_position = losses.argmin()

            # Запоминаем разбиение с наименьшей ошибкой
            if losses[best_position] < best_loss - 1e-12:
                best_loss = losses[best_position]

                threshold = (
                    sorted_values[best_position] + sorted_values[best_position + 1]
                ) / 2

                mask = X[:, column] <= threshold

                best_split = (column, threshold, mask)

        # Если улучшить разбиение нельзя, создаём лист
        if best_split is None:
            return value

        column, threshold, mask = best_split

        # Строим левое и правое поддеревья
        left = self.grow(X[mask], y[mask], current_depth + 1)

        right = self.grow(X[~mask], y[~mask], current_depth + 1)

        return column, threshold, left, right

    def predict(self, X):
        predictions = []

        for sample in X:
            node = self.root

            # Спускаемся по дереву до листа
            while isinstance(node, tuple):
                column, threshold, left, right = node

                if sample[column] <= threshold:
                    node = left
                else:
                    node = right

            predictions.append(node)

        return np.array(predictions)


# Лабораторная работа 4. Случайный лес
class Forest:
    def __init__(self, classification, n=30, depth=None, leaf=1, features=None):
        self.classification = classification
        self.n = n
        self.depth = depth
        self.leaf = leaf
        self.features = features

    def fit(self, X, y):
        # Преобразуем данные в массивы NumPy
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        self.trees = []

        rng = np.random.default_rng(42)
        features_count = X.shape[1]

        # Определяем количество используемых признаков
        if self.features == "sqrt":
            selected_features = max(1, int(np.sqrt(features_count)))

        elif self.features == -1:
            selected_features = features_count

        elif self.features is None:
            if self.classification:
                selected_features = max(1, int(np.sqrt(features_count)))
            else:
                selected_features = features_count

        else:
            selected_features = self.features

        # Обучаем отдельные деревья
        for i in range(self.n):
            # Формируем случайную выборку с возвращением
            indices = rng.integers(0, len(X), size=len(X))

            X_sample = X[indices]
            y_sample = y[indices]

            tree = Tree(
                classification=self.classification,
                depth=self.depth,
                leaf=self.leaf,
                features=selected_features,
                seed=i,
            )

            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

        return self

    def predict(self, X):
        # Собираем предсказания всех деревьев
        predictions = []

        for tree in self.trees:
            predictions.append(tree.predict(X))

        predictions = np.array(predictions)

        if self.classification:
            result = []

            # Выбираем класс большинством голосов
            for votes in predictions.T:
                counts = np.bincount(votes.astype(int))
                result.append(counts.argmax())

            return np.array(result)

        # Для регрессии усредняем предсказания
        return predictions.mean(axis=0)


# Лабораторная работа 5. Градиентный бустинг
class Boost:
    def __init__(self, classification, n=30, depth=3, rate=0.1, leaf=1):
        self.classification = classification
        self.n = n
        self.depth = depth
        self.rate = rate
        self.leaf = leaf

    def softmax(self, scores):
        # Преобразуем оценки модели в вероятности классов
        scores = scores - scores.max(axis=1, keepdims=True)

        exponentials = np.exp(scores)

        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).ravel()

        self.trees = []

        if self.classification:
            self.fit_classification(X, y)
        else:
            self.fit_regression(X, y)

        return self

    def fit_classification(self, X, y):
        # Преобразуем метки классов в one-hot представление
        classes_count = int(y.max()) + 1

        targets = np.eye(classes_count)[y.astype(int)]

        # Начальные оценки на основе частот классов
        self.init = np.log(targets.mean(axis=0) + 1e-12)

        scores = np.tile(self.init, (len(y), 1))

        for _ in range(self.n):
            probabilities = self.softmax(scores)

            stage = []

            # На каждой итерации обучаем дерево для каждого класса
            for class_index in range(classes_count):
                residuals = targets[:, class_index] - probabilities[:, class_index]

                tree = Tree(classification=False, depth=self.depth, leaf=self.leaf)

                tree.fit(X, residuals)

                # Обновляем оценки модели
                scores[:, class_index] += self.rate * tree.predict(X)

                stage.append(tree)

            self.trees.append(stage)

    def fit_regression(self, X, y):
        # Начальное предсказание — среднее целевой переменной
        self.init = y.mean()

        predictions = np.full(len(y), self.init, dtype=float)

        for _ in range(self.n):
            # Вычисляем ошибки текущей модели
            residuals = y - predictions

            # Обучаем дерево на ошибках предыдущих моделей
            tree = Tree(classification=False, depth=self.depth, leaf=self.leaf)

            tree.fit(X, residuals)

            # Корректируем предсказания
            predictions += self.rate * tree.predict(X)

            self.trees.append(tree)

    def predict(self, X):
        X = np.asarray(X)

        if self.classification:
            scores = np.tile(self.init, (len(X), 1))

            for stage in self.trees:
                for class_index, tree in enumerate(stage):
                    scores[:, class_index] += self.rate * tree.predict(X)

            return scores.argmax(axis=1)

        predictions = np.full(len(X), self.init, dtype=float)

        for tree in self.trees:
            predictions += self.rate * tree.predict(X)

        return predictions

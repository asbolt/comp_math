"""Численные методы для нелинейных уравнений и систем."""

import numpy as np


def bisection(f, a, b, tol=1e-10, max_iter=1000):
    """Метод половинного деления. Возвращает (корень, история)."""
    a, b = float(a), float(b)
    fa, fb = float(f(a)), float(f(b))

    if fa == 0:
        return a, [a]
    if fb == 0:
        return b, [b]
    if fa * fb >= 0:
        raise ValueError("На концах отрезка нет смены знака.")

    history = []
    for _ in range(max_iter):
        c = (a + b) / 2
        fc = float(f(c))
        history.append(c)

        if fc == 0 or (b - a) / 2 <= tol:
            return c, history

        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    raise RuntimeError("Превышено максимальное число итераций метода бисекции.")


def fixed_point(phi, x0, q, tol=1e-10, max_iter=10000):
    """Метод простой итерации с апостериорной оценкой через коэффициент сжатия q."""
    if not 0 <= q < 1:
        raise ValueError("Коэффициент q должен удовлетворять 0 <= q < 1.")

    x = float(x0)
    history = []

    for _ in range(max_iter):
        x_new = float(phi(x))
        history.append(x_new)
        error_bound = q / (1 - q) * abs(x_new - x)

        if error_bound <= tol:
            return x_new, history

        x = x_new

    raise RuntimeError("Метод простой итерации не сошёлся за заданное число шагов.")


def newton_scalar(f, df, x0, tol=1e-10, modified=False, max_iter=10000):
    """Метод Ньютона; при modified=True производная фиксируется в начальной точке."""
    x = float(x0)
    frozen_derivative = float(df(x0)) if modified else None
    history = []

    for _ in range(max_iter):
        derivative = frozen_derivative if modified else float(df(x))
        if abs(derivative) < 1e-14:
            raise ZeroDivisionError("Производная слишком близка к нулю.")

        x_new = x - float(f(x)) / derivative
        history.append(x_new)

        if abs(x_new - x) <= tol and abs(float(f(x_new))) <= tol:
            return x_new, history

        x = x_new

    raise RuntimeError("Метод Ньютона не сошёлся за заданное число шагов.")


def inf_norm(vector):
    """Норма вектора бесконечность."""
    return float(np.linalg.norm(np.asarray(vector, dtype=float), ord=np.inf))


def fixed_point_system(phi, z0, q, tol=1e-12, max_iter=10000):
    """Метод простой итерации для системы."""
    if not 0 <= q < 1:
        raise ValueError("Коэффициент q должен удовлетворять 0 <= q < 1.")

    z = np.asarray(z0, dtype=float)
    history = []

    for _ in range(max_iter):
        z_new = np.asarray(phi(z), dtype=float)
        history.append(z_new.copy())
        error_bound = q / (1 - q) * inf_norm(z_new - z)

        if error_bound <= tol:
            return z_new, history

        z = z_new

    raise RuntimeError("Простые итерации для системы не сошлись.")


def newton_system(F, J, z0, tol=1e-12, modified=False, max_iter=10000):
    """Метод Ньютона для системы. СЛАУ решается через numpy.linalg.solve."""
    z = np.asarray(z0, dtype=float)
    frozen_jacobian = np.asarray(J(z), dtype=float) if modified else None
    history = []

    for _ in range(max_iter):
        jacobian = frozen_jacobian if modified else np.asarray(J(z), dtype=float)
        delta = np.linalg.solve(jacobian, np.asarray(F(z), dtype=float))
        z_new = z - delta
        history.append(z_new.copy())

        if inf_norm(z_new - z) <= tol and inf_norm(F(z_new)) <= tol:
            return z_new, history

        z = z_new

    raise RuntimeError("Метод Ньютона для системы не сошёлся.")


def solve_scalar_all(f, df, phi, q, bracket, x0, tol=1e-10):
    """Решает скалярное уравнение четырьмя методами."""
    a, b = bracket
    return {
        "Половинное деление": bisection(f, a, b, tol),
        "Простая итерация": fixed_point(phi, x0, q, tol),
        "Ньютон": newton_scalar(f, df, x0, tol),
        "Модифицированный Ньютон": newton_scalar(f, df, x0, tol, modified=True),
    }


def solve_system_all(F, J, phi, q, z0, tol=1e-12):
    """Решает систему простой итерацией, методом Ньютона и модифицированным Ньютоном."""
    return {
        "Простая итерация": fixed_point_system(phi, z0, q, tol),
        "Ньютон": newton_system(F, J, z0, tol),
        "Модифицированный Ньютон": newton_system(F, J, z0, tol, modified=True),
    }

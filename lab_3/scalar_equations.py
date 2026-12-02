"""Скалярные уравнения из лабораторной работы № 3 (IV.12.3)."""

import numpy as np

from numerical_methods import solve_scalar_all, bisection

EPS = 1e-10


# IV.12.3, д: arctan(x - 1) + 2x = 0

def f_d(x):
    return np.arctan(x - 1) + 2 * x


def df_d(x):
    return 1 / (1 + (x - 1) ** 2) + 2


def phi_d(x):
    return -0.5 * np.arctan(x - 1)


# IV.12.3, и: x^2 - exp(x/5) = 0

def f_i(x):
    return x * x - np.exp(x / 5)


def df_i(x):
    return 2 * x - 0.2 * np.exp(x / 5)


def phi_i(x):
    return np.exp(x / 10)


def run_scalar_equations():
    """Выполняет расчёты и возвращает результаты в виде словаря."""
    result = {}

    result["IV.12.3, д"] = solve_scalar_all(
        f_d, df_d, phi_d, q=0.5, bracket=(0, 1), x0=0.5, tol=EPS
    )

    result["IV.12.3, и (корень на [1, 2])"] = solve_scalar_all(
        f_i, df_i, phi_i, q=0.13, bracket=(1, 2), x0=1.5, tol=EPS
    )

    # Два дополнительных корня уравнения IV.12.3, и:
    result["IV.12.3, и (дополнительные корни)"] = {
        "Отрицательный корень": bisection(f_i, -1, -0.5, tol=EPS),
        "Большой положительный корень": bisection(f_i, 30, 40, tol=EPS),
    }

    return result

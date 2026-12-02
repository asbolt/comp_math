"""Системы нелинейных уравнений из лабораторной работы № 3."""

import numpy as np

from numerical_methods import solve_system_all, inf_norm


# IV.12.4, а
def F_a(z):
    x, y = z
    return np.array([
        np.sin(x + 1) - y - 1.2,
        2 * x + np.cos(y) - 2,
    ])


def J_a(z):
    x, y = z
    return np.array([
        [np.cos(x + 1), -1],
        [2, -np.sin(y)],
    ])


def phi_a(z):
    x, y = z
    return np.array([
        1 - 0.5 * np.cos(y),
        np.sin(x + 1) - 1.2,
    ])


# IV.12.6, г
def F_g(z):
    x, y = z
    return np.array([
        np.sin(x) - y - 1.32,
        np.cos(y) - x + 0.85,
    ])


def J_g(z):
    x, y = z
    return np.array([
        [np.cos(x), -1],
        [-1, -np.sin(y)],
    ])


def phi_g(z):
    x, y = z
    return np.array([
        0.85 + np.cos(y),
        np.sin(x) - 1.32,
    ])


def run_systems():
    """Выполняет расчёты обеих систем тремя численными методами."""
    result_a = solve_system_all(
        F_a, J_a, phi_a, q=0.25, z0=[0.55, -0.25], tol=1e-12
    )
    result_g = solve_system_all(
        F_g, J_g, phi_g, q=0.36, z0=[1.75, -0.33], tol=1e-12
    )

    # Контроль невязок решений, выбранных методом Ньютона.
    solution_a = result_a["Ньютон"][0]
    solution_g = result_g["Ньютон"][0]
    assert inf_norm(F_a(solution_a)) < 1e-10
    assert inf_norm(F_g(solution_g)) < 1e-10

    return {
        "IV.12.4, а": result_a,
        "IV.12.6, г": result_g,
    }

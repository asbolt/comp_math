"""Точка входа: запуск всех вычислений лабораторной работы № 3."""

import numpy as np

from numerical_methods import inf_norm
from scalar_equations import f_d, f_i, run_scalar_equations
from nonlinear_systems import F_a, F_g, run_systems


def print_scalar_results(results):
    print("\n" + "=" * 72)
    print("СКАЛЯРНЫЕ УРАВНЕНИЯ")
    print("=" * 72)

    for task, methods in results.items():
        print(f"\n{task}")
        for method, (root, history) in methods.items():
            residual = abs(float(f_d(root))) if task == "IV.12.3, д" else (
                abs(float(f_i(root))) if "корень на" in task or method in (
                    "Отрицательный корень", "Большой положительный корень"
                ) else float("nan")
            )
            print(
                f"  {method:32s} x = {root:.12f}; "
                f"итераций = {len(history):3d}; невязка = {residual:.3e}"
            )


def print_system_results(results):
    print("\n" + "=" * 72)
    print("СИСТЕМЫ НЕЛИНЕЙНЫХ УРАВНЕНИЙ")
    print("=" * 72)

    residual_functions = {
        "IV.12.4, а": F_a,
        "IV.12.6, г": F_g,
    }

    for task, methods in results.items():
        print(f"\n{task}")
        F = residual_functions[task]
        for method, (solution, history) in methods.items():
            print(
                f"  {method:32s} x = {solution[0]:.12f}; "
                f"y = {solution[1]:.12f}; итераций = {len(history):3d}; "
                f"невязка = {inf_norm(F(solution)):.3e}"
            )


def main():
    scalar_results = run_scalar_equations()
    system_results = run_systems()

    print_scalar_results(scalar_results)
    print_system_results(system_results)

    # Контрольные ответы, округлённые до требуемой точности.
    x_d = scalar_results["IV.12.3, д"]["Ньютон"][0]
    x_i = scalar_results["IV.12.3, и (корень на [1, 2])"]["Ньютон"][0]
    z_a = system_results["IV.12.4, а"]["Ньютон"][0]
    z_g = system_results["IV.12.6, г"]["Ньютон"][0]

    print("\n" + "=" * 72)
    print("ИТОГОВЫЕ ОТВЕТЫ")
    print("=" * 72)
    print(f"IV.12.3, д: x = {x_d:.10f}")
    print(f"IV.12.3, и: x = {x_i:.10f}")
    print(f"IV.12.4, а: x = {z_a[0]:.3f}, y = {z_a[1]:.3f}")
    print(f"IV.12.6, г: x = {z_g[0]:.5f}, y = {z_g[1]:.5f}")
    print("\nВсе вычисления завершены.")


if __name__ == "__main__":
    main()

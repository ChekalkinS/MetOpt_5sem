"""Вычисления для условной оптимизации методом множителей Лагранжа."""

from __future__ import annotations

from typing import Any, Sequence

import sympy as sp


def build_lagrangian(
    objective: sp.Expr,
    constraints: Sequence[sp.Expr],
    multipliers: Sequence[sp.Symbol],
) -> sp.Expr:
    """Строит функцию Лагранжа для заданной цели и ограничений."""
    if len(constraints) != len(multipliers):
        raise ValueError("The number of constraints must match the number of multipliers.")

    return sp.expand(objective + sum(multiplier * constraint
                                    for multiplier, constraint in zip(multipliers, constraints)))


def build_stationarity_system(
    lagrangian: sp.Expr,
    variables: Sequence[sp.Symbol],
    constraints: Sequence[sp.Expr],
    multipliers: Sequence[sp.Symbol],
) -> tuple[list[sp.Expr], list[sp.Symbol]]:
    """Формирует уравнения стационарности и упорядоченный список неизвестных."""
    if len(constraints) != len(multipliers):
        raise ValueError("Количество ограничений должно совпадать с количеством множителей.")
    equations = [sp.diff(lagrangian, variable) for variable in variables]
    equations.extend(constraints)

    return equations, [*variables, *multipliers]


def _is_real_expression(expression: sp.Expr) -> bool:
    """Проверяет действительность символьного выражения без преобразования в float."""
    if expression.is_real is not None:
        return bool(expression.is_real)
    return sp.simplify(sp.im(expression)) == 0


def solve_stationarity_system(
    equations: Sequence[sp.Expr], unknowns: Sequence[sp.Symbol]
) -> list[dict[sp.Symbol, sp.Expr]]:
    """Находит все полные действительные решения системы стационарности."""
    try:
        raw_solutions = sp.solve(list(equations), list(unknowns), dict=True)
    except (NotImplementedError, ValueError) as error:
        raise RuntimeError("Не удалось решить систему стационарности средствами SymPy.") from error

    if not raw_solutions:
        return []

    solutions: list[dict[sp.Symbol, sp.Expr]] = []
    for solution in raw_solutions:
        # Неполное словарное решение не задает точку в полном пространстве
        # переменных и множителей, поэтому его нельзя анализировать далее.
        if not isinstance(solution, dict) or any(unknown not in solution for unknown in unknowns):
            raise ValueError("SymPy вернул неподдерживаемое неполное или параметрическое решение.")

        exact_solution = {unknown: sp.simplify(solution[unknown]) for unknown in unknowns}
        remaining_parameters = set().union(
            *(value.free_symbols for value in exact_solution.values())
        ) - set(unknowns)
        if remaining_parameters:
            raise ValueError("SymPy вернул параметрическое решение с неподдерживаемыми параметрами.")
        if all(_is_real_expression(value) for value in exact_solution.values()):
            solutions.append(exact_solution)
    return solutions


def find_singular_feasible_points(
    variables: Sequence[sp.Symbol], constraints: Sequence[sp.Expr]
) -> list[dict[sp.Symbol, sp.Expr]]:
    """Ищет особые допустимые точки для одного ограничения в двух переменных."""
    if len(variables) != 2 or len(constraints) != 1:
        raise ValueError("Singular-point analysis requires one constraint and two variables.")

    constraint = constraints[0]
    equations = [constraint, *(sp.diff(constraint, variable) for variable in variables)]
    return solve_stationarity_system(equations, list(variables))


def _classify_second_order(
    lagrangian: sp.Expr,
    variables: Sequence[sp.Symbol],
    constraint: sp.Expr,
    solution: dict[sp.Symbol, sp.Expr],
) -> tuple[str, sp.Expr | None]:
    """Классифицирует точку по знаку формы Гессе на касательной прямой."""
    gradient = sp.Matrix([sp.diff(constraint, variable) for variable in variables])
    gradient_at_point = sp.simplify(gradient.subs(solution))
    squared_norm = sp.simplify(gradient_at_point.dot(gradient_at_point))
    if squared_norm == 0:
        return "classification is unavailable: singular constraint gradient", None

    # Вектор (-h_y, h_x) ортогонален градиенту h и задает касательное
    # направление. Нормировка необходима для значения q = t^T H_L t.
    tangent = sp.Matrix([-gradient_at_point[1], gradient_at_point[0]]) / sp.sqrt(squared_norm)
    hessian = sp.hessian(lagrangian, variables)
    hessian_at_point = hessian.subs(solution)
    quadratic_form = sp.simplify((tangent.T * hessian_at_point * tangent)[0])

    if quadratic_form.is_positive:
        return "strict local minimum", quadratic_form
    if quadratic_form.is_negative:
        return "strict local maximum", quadratic_form
    if quadratic_form == 0:
        return "second-order condition is inconclusive", quadratic_form
    return "second-order condition has undetermined sign", quadratic_form


def analyze_candidate(
    objective: sp.Expr,
    constraints: Sequence[sp.Expr],
    lagrangian: sp.Expr,
    variables: Sequence[sp.Symbol],
    multipliers: Sequence[sp.Symbol],
    solution: dict[sp.Symbol, sp.Expr],
) -> dict[str, Any]:
    """Вычисляет допустимость, значение цели и второй порядок для кандидата."""
    if len(variables) != 2:
        raise ValueError("Анализ кандидата поддерживает ровно две исходные переменные.")
    if len(constraints) != 1:
        raise ValueError("Анализ кандидата поддерживает ровно одно ограничение.")
    if len(multipliers) != 1:
        raise ValueError("Анализ кандидата поддерживает ровно один множитель Лагранжа.")
    if not isinstance(solution, dict) or any(key not in solution for key in [*variables, *multipliers]):
        raise ValueError("Решение должно содержать обе переменные и множитель Лагранжа.")
    coordinates = {variable: sp.simplify(solution[variable]) for variable in variables}
    multiplier_values = {
        multiplier: sp.simplify(solution[multiplier]) for multiplier in multipliers
    }
    residuals = [sp.simplify(constraint.subs(coordinates)) for constraint in constraints]
    is_feasible = all(residual == 0 for residual in residuals)
    objective_value = sp.simplify(objective.subs(coordinates))

    classification = "точка недопустима; классификация не выполнялась"
    quadratic_form: sp.Expr | None = None
    if is_feasible:
        classification, quadratic_form = _classify_second_order(
            lagrangian, variables, constraints[0], solution
        )

    return {
        "coordinates": coordinates,
        "multipliers": multiplier_values,
        "constraint_residuals": residuals,
        "is_feasible": is_feasible,
        "objective_value": objective_value,
        "classification": classification,
        "second_order_form": quadratic_form,
    }


def select_extrema(
    candidates: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Выбирает допустимых кандидатов с минимальным и максимальным значениями цели."""
    feasible_candidates = [candidate for candidate in candidates if candidate["is_feasible"]]
    if not feasible_candidates:
        return None, None

    # Численная оценка используется только для сравнения, а возвращаемые
    # словари сохраняют исходные точные значения SymPy.
    minimum = min(feasible_candidates, key=lambda item: sp.N(item["objective_value"]))
    maximum = max(feasible_candidates, key=lambda item: sp.N(item["objective_value"]))
    return minimum, maximum

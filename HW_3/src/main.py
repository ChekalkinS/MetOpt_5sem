"""Запуск решения варианта 13 лабораторной работы."""

import sympy as sp

from src.lagrange import (
    analyze_candidate,
    build_lagrangian,
    build_stationarity_system,
    find_singular_feasible_points,
    select_extrema,
    solve_stationarity_system,
)


CLASSIFICATION_LABELS = {
    "strict local minimum": "строгий локальный минимум",
    "strict local maximum": "строгий локальный максимум",
    "second-order condition is inconclusive": "условие второго порядка не дает вывода",
    "second-order condition has undetermined sign": "знак формы второго порядка не определен",
    "classification is unavailable: singular constraint gradient": "классификация невозможна: градиент ограничения равен нулю",
    "точка недопустима; классификация не выполнялась": "точка недопустима; классификация не выполнялась",
}


def _print_candidate(title: str, candidate: dict[str, object]) -> None:
    """Выводит данные кандидата с русскими подписями."""
    classification = str(candidate["classification"])
    print(title)
    print("  координаты:", candidate["coordinates"])
    print("  множители Лагранжа:", candidate["multipliers"])
    print("  невязки ограничений:", candidate["constraint_residuals"])
    print("  допустимость:", "да" if candidate["is_feasible"] else "нет")
    print("  значение целевой функции:", candidate["objective_value"])
    print("  классификация:", CLASSIFICATION_LABELS.get(classification, classification))
    print("  квадратичная форма второго порядка:", candidate["second_order_form"])


def _same_point(first: dict[str, object], second: dict[str, object]) -> bool:
    """Сравнивает кандидатов по точным координатам."""
    first_coordinates = first["coordinates"]
    second_coordinates = second["coordinates"]
    return all(
        sp.simplify(first_coordinates[variable] - second_coordinates[variable]) == 0
        for variable in first_coordinates
    )


def _distinct_feasible_candidates(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    """Возвращает представителей различных допустимых точек."""
    distinct: list[dict[str, object]] = []
    for candidate in candidates:
        if candidate["is_feasible"] and not any(_same_point(candidate, point) for point in distinct):
            distinct.append(candidate)
    return distinct


def main() -> None:
    """Формирует и решает систему Лагранжа для варианта 13."""
    x, y, lam = sp.symbols("x y lam", real=True)
    variables = [x, y]
    multipliers = [lam]
    objective = (x - 1) ** 2 + (y + 2) ** 2
    constraints = [x**2 + y**2 - 1]

    lagrangian = build_lagrangian(objective, constraints, multipliers)
    equations, unknowns = build_stationarity_system(lagrangian, variables, constraints, multipliers)
    solutions = solve_stationarity_system(equations, unknowns)
    candidates = [
        analyze_candidate(objective, constraints, lagrangian, variables, multipliers, solution)
        for solution in solutions
    ]
    singular_points = find_singular_feasible_points(variables, constraints)
    if singular_points:
        raise RuntimeError("Найдены особые допустимые точки; их классификация пока не реализована.")
    minimum, maximum = select_extrema(candidates)
    if minimum is None or maximum is None:
        raise RuntimeError(
            "Среди найденных кандидатов недостаточно допустимых точек "
            "для определения глобального минимума и максимума."
        )
    distinct_feasible = _distinct_feasible_candidates(candidates)
    if len(distinct_feasible) != 2:
        raise RuntimeError(
            "Для варианта 13 требуется ровно две различные допустимые точки; "
            f"найдено: {len(distinct_feasible)}."
        )
    if _same_point(minimum, maximum):
        raise RuntimeError(
            "Кандидаты глобального минимума и максимума должны соответствовать "
            "двум различным допустимым точкам."
        )

    print("Целевая функция:", objective)
    print("Ограничения:", constraints)
    print("Функция Лагранжа:", lagrangian)
    print("Система стационарности:")
    for equation in equations:
        print("  ", equation, "= 0")

    print("\nДействительные кандидаты:")
    for index, candidate in enumerate(candidates, start=1):
        _print_candidate(f"Кандидат {index}:", candidate)

    print("\nОсобые допустимые точки:", singular_points or "не найдены")
    _print_candidate("Кандидат на глобальный минимум:", minimum)
    _print_candidate("Кандидат на глобальный максимум:", maximum)
    print(
        "Глобальное сравнение обосновано непустотой и компактностью единичной окружности, "
        "непрерывностью целевой функции и ненулевым градиентом ограничения на ней."
    )


if __name__ == "__main__":
    main()

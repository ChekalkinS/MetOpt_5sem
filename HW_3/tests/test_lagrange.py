"""Проверки реализации метода множителей Лагранжа."""

import sympy as sp
import pytest
import src.main as main_module

from src.lagrange import (
    analyze_candidate,
    build_lagrangian,
    build_stationarity_system,
    find_singular_feasible_points,
    select_extrema,
    solve_stationarity_system,
)


def make_problem() -> tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Expr, list[sp.Expr]]:
    """Создает символьные данные варианта 13."""
    x, y, lam = sp.symbols("x y lam", real=True)
    return x, y, lam, (x - 1) ** 2 + (y + 2) ** 2, [x**2 + y**2 - 1]


def test_lagrangian_and_stationarity_system() -> None:
    x, y, lam, objective, constraints = make_problem()
    lagrangian = build_lagrangian(objective, constraints, [lam])
    equations, unknowns = build_stationarity_system(lagrangian, [x, y], constraints, [lam])

    assert sp.simplify(lagrangian - (objective + lam * constraints[0])) == 0
    assert equations == [2 * lam * x + 2 * x - 2, 2 * lam * y + 2 * y + 4, constraints[0]]
    assert unknowns == [x, y, lam]


def test_solution_analysis_and_extrema() -> None:
    x, y, lam, objective, constraints = make_problem()
    lagrangian = build_lagrangian(objective, constraints, [lam])
    equations, unknowns = build_stationarity_system(lagrangian, [x, y], constraints, [lam])
    solutions = solve_stationarity_system(equations, unknowns)
    candidates = [
        analyze_candidate(objective, constraints, lagrangian, [x, y], [lam], solution)
        for solution in solutions
    ]
    candidates.sort(key=lambda item: sp.N(item["objective_value"]))

    assert len(solutions) == 2
    assert all(candidate["is_feasible"] for candidate in candidates)
    assert all(candidate["constraint_residuals"] == [0] for candidate in candidates)
    assert candidates[0]["classification"] == "strict local minimum"
    assert candidates[1]["classification"] == "strict local maximum"
    assert candidates[0]["objective_value"] == 6 - 2 * sp.sqrt(5)
    assert candidates[1]["objective_value"] == 6 + 2 * sp.sqrt(5)

    minimum, maximum = select_extrema(candidates)
    assert minimum == candidates[0]
    assert maximum == candidates[1]

    assert candidates[0]["coordinates"] == {x: 1 / sp.sqrt(5), y: -2 / sp.sqrt(5)}
    assert candidates[1]["coordinates"] == {x: -1 / sp.sqrt(5), y: 2 / sp.sqrt(5)}
    assert candidates[0]["multipliers"] == {lam: sp.sqrt(5) - 1}
    assert candidates[1]["multipliers"] == {lam: -sp.sqrt(5) - 1}
    assert candidates[0]["second_order_form"] == 2 * sp.sqrt(5)
    assert candidates[1]["second_order_form"] == -2 * sp.sqrt(5)


def test_constraint_has_no_singular_feasible_points() -> None:
    x, y, _, _, constraints = make_problem()
    assert find_singular_feasible_points([x, y], constraints) == []


def test_build_stationarity_system_rejects_mismatched_counts() -> None:
    x, y, lam, objective, constraints = make_problem()
    lagrangian = build_lagrangian(objective, constraints, [lam])
    with pytest.raises(ValueError, match="Количество ограничений"):
        build_stationarity_system(lagrangian, [x, y], constraints, [])


def test_empty_solver_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sp, "solve", lambda *args, **kwargs: [])
    assert solve_stationarity_system([], []) == []


def test_solver_error_preserves_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    cause = NotImplementedError("solver failure")
    def fail(*args: object, **kwargs: object) -> None:
        raise cause
    monkeypatch.setattr(sp, "solve", fail)
    with pytest.raises(RuntimeError) as error:
        solve_stationarity_system([], [])
    assert error.value.__cause__ is cause


@pytest.mark.parametrize("result", [[{}], [{sp.Symbol("x"): sp.Symbol("a")} ]])
def test_unsupported_solver_results_are_reported(
    monkeypatch: pytest.MonkeyPatch, result: list[dict[sp.Symbol, sp.Expr]]
) -> None:
    x = sp.Symbol("x")
    monkeypatch.setattr(sp, "solve", lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match="неполное|параметрическое"):
        solve_stationarity_system([x], [x])


def test_analyze_candidate_rejects_invalid_configuration() -> None:
    x, y, lam, objective, constraints = make_problem()
    lagrangian = build_lagrangian(objective, constraints, [lam])
    good_solution = {x: 0, y: 0, lam: 0}
    with pytest.raises(ValueError, match="две исходные"):
        analyze_candidate(objective, constraints, lagrangian, [x], [lam], good_solution)
    with pytest.raises(ValueError, match="одно ограничение"):
        analyze_candidate(objective, [], lagrangian, [x, y], [lam], good_solution)
    with pytest.raises(ValueError, match="один множитель"):
        analyze_candidate(objective, constraints, lagrangian, [x, y], [], good_solution)
    with pytest.raises(ValueError, match="содержать"):
        analyze_candidate(objective, constraints, lagrangian, [x, y], [lam], {x: 0})


def test_select_extrema_empty_candidates() -> None:
    assert select_extrema([]) == (None, None)


def test_select_extrema_all_candidates_infeasible() -> None:
    assert select_extrema([{"is_feasible": False, "objective_value": sp.Integer(1)}]) == (None, None)


@pytest.mark.parametrize("extrema", [(None, None), ({"is_feasible": True}, None)])
def test_main_rejects_missing_global_extrema(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extrema: tuple[object, object]
) -> None:
    monkeypatch.setattr(main_module, "select_extrema", lambda candidates: extrema)
    with pytest.raises(RuntimeError, match="глобального минимума и максимума"):
        main_module.main()
    assert "Глобальное сравнение обосновано" not in capsys.readouterr().out


@pytest.mark.parametrize("candidate_count", [1, 2])
def test_main_requires_two_distinct_feasible_points(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    candidate_count: int,
) -> None:
    x, y, lam = sp.symbols("x y lam", real=True)
    same_solution = {x: 1 / sp.sqrt(5), y: -2 / sp.sqrt(5), lam: sp.sqrt(5) - 1}
    monkeypatch.setattr(
        main_module, "solve_stationarity_system", lambda equations, unknowns: [same_solution] * candidate_count
    )
    if candidate_count == 2:
        original_analyze = main_module.analyze_candidate
        duplicate = original_analyze(
            (x - 1) ** 2 + (y + 2) ** 2,
            [x**2 + y**2 - 1],
            (x - 1) ** 2 + (y + 2) ** 2 + lam * (x**2 + y**2 - 1),
            [x, y], [lam], same_solution,
        )
        monkeypatch.setattr(main_module, "analyze_candidate", lambda *args: duplicate)

    with pytest.raises(RuntimeError, match="ровно две различные допустимые точки"):
        main_module.main()
    output = capsys.readouterr().out
    assert "Глобальное сравнение обосновано" not in output


def test_two_distinct_feasible_points_pass_check() -> None:
    x, y = sp.symbols("x y", real=True)
    candidates = [
        {"coordinates": {x: 1, y: 0}, "is_feasible": True},
        {"coordinates": {x: -1, y: 0}, "is_feasible": True},
    ]
    assert len(main_module._distinct_feasible_candidates(candidates)) == 2


def test_russian_candidate_formatting(capsys: pytest.CaptureFixture[str]) -> None:
    main_module._print_candidate("Результат:", {
        "coordinates": {"x": 1}, "multipliers": {"lam": 2},
        "constraint_residuals": [0], "is_feasible": True,
        "objective_value": 3, "classification": "strict local minimum",
        "second_order_form": 4,
    })
    output = capsys.readouterr().out
    assert "координаты:" in output
    assert "множители Лагранжа:" in output
    assert "невязки ограничений:" in output
    assert "допустимость: да" in output
    assert "значение целевой функции:" in output
    assert "классификация: строгий локальный минимум" in output
    assert "квадратичная форма второго порядка:" in output
    assert "strict local minimum" not in output

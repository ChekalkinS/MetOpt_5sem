"""Вариант 13: Bees Algorithm со встроенным методом ломаных.

"""
from __future__ import annotations

import numpy as np

DEFAULTS = dict(mode="hybrid", pop_size=20, selected=5, elite=2,
                elite_budget=40, site_budget=20, initial_radius=0.1,
                lipschitz_factor=1.2, pilot=5, shrink=0.95,
                line_budget=50, line_passes=3)


class Budget:
    """Единственный путь вычисления целевой функции, с учётом рекорда."""
    def __init__(self, f, bounds, max_nfe, constraints=None):
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("bounds должен содержать два непустых конечных интервала")
        if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
            raise ValueError("max_nfe должен быть положительным целым")
        self.f, self.lo, self.hi = f, bounds[:, 0], bounds[:, 1]
        self.max_nfe, self.nfe = int(max_nfe), 0
        self.constraints = tuple(constraints or ())
        self.best_x, self.best_f = None, float("inf")
        self.history, self.trajectory, self.switches, self.snapshots = [], [], [], []
        self.counts = {"scout": 0, "site": 0}
        self._phase = None

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def eval(self, x, phase):
        if not self.left:
            raise RuntimeError("бюджет исчерпан")
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        if phase != self._phase:
            self.switches.append((self.nfe, phase))
            self._phase = phase
        value = float(self.f(x))
        self.nfe += 1
        self.counts[phase] += 1
        violation = sum(max(0.0, float(g(x))) for g in self.constraints)
        score = value + 1e6 * violation
        if violation == 0 and value < self.best_f:
            self.best_x, self.best_f = x.copy(), value
            self.trajectory.append((self.nfe, x.copy()))
        self.history.append(self.best_f)
        return score

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.asarray(points, dtype=float).copy()))

    def result(self):
        if self.best_x is None:
            raise ValueError("не найдена допустимая точка")
        return dict(x=self.best_x.copy(), f=self.best_f, nfe=self.nfe,
                    history=self.history, trajectory=self.trajectory,
                    switches=self.switches, snapshots=self.snapshots,
                    counts=self.counts.copy())


def piyavskii_step(points, L):
    """Интервал с минимальной оценкой; точки (координата, значение) отсортированы."""
    candidates = []
    for (a, fa), (b, fb) in zip(points, points[1:]):
        x = (a + b) / 2 - (fb - fa) / (2 * L)
        lower = (fa + fb - L * (b - a)) / 2
        candidates.append((lower, x, a, b))
    return min(candidates) if candidates else None


def line_search(B, center, center_value, axis, radius, allowance, factor, pilot):
    """Одномерный поиск; возвращает точку, оценку, наклон и масштаб значений."""
    lo = max(B.lo[axis], center[axis] - radius)
    hi = min(B.hi[axis], center[axis] + radius)
    if hi <= lo or allowance <= 0 or B.left == 0:
        return center.copy(), center_value, 0.0, 0.0
    points = [(float(center[axis]), float(center_value))]
    stop = B.nfe + min(allowance, B.left)
    best_x, best_val = center.copy(), center_value
    tol = 1e-12 * max(1.0, abs(lo), abs(hi), hi - lo)

    def sample(t):
        nonlocal best_x, best_val
        point = center.copy()
        point[axis] = t
        val = B.eval(point, "site")
        points.append((float(t), val))
        if val < best_val:
            best_x, best_val = point, val

    for t in np.linspace(lo, hi, max(2, pilot)):
        if B.nfe >= stop:
            break
        if all(abs(t - x) > tol for x, _ in points):
            sample(float(t))

    slope = 0.0
    while B.nfe < stop:
        points.sort()
        slope = max((abs((v2-v1)/(x2-x1)) for (x1,v1),(x2,v2)
                     in zip(points, points[1:]) if x2-x1 > tol), default=0.0)
        L = max(1e-12, factor * slope)
        step = piyavskii_step(points, L)
        if step is None:
            break
        _, t, a, b = step
        if b-a <= 2*tol:
            break
        t = min(max(t, a + tol), b - tol)
        if any(abs(t-x) <= tol for x, _ in points):
            break
        sample(t)
    points.sort()
    slope = max((abs((v2-v1)/(x2-x1)) for (x1,v1),(x2,v2)
                 in zip(points, points[1:]) if x2-x1 > tol), default=0.0)
    scale = max(v for _, v in points) - min(v for _, v in points)
    return best_x, best_val, factor * slope, scale


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    if p["mode"] not in ("hybrid", "bees", "pl"):
        raise ValueError("mode должен быть hybrid, bees или pl")
    n, m, e = p["pop_size"], p["selected"], p["elite"]
    if not (isinstance(n, int) and isinstance(m, int) and isinstance(e, int) and 1 <= e <= m <= n and n > m):
        raise ValueError("требуется 1 <= elite <= selected < pop_size")
    if (p["elite_budget"] < 2 or p["site_budget"] < 2 or p["pilot"] < 2
            or p["lipschitz_factor"] <= 1 or not 0 < p["initial_radius"] <= 1
            or not 0 < p["shrink"] < 1 or p["line_budget"] < 1 or p["line_passes"] < 1):
        raise ValueError("некорректные параметры поиска")
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    width = B.hi - B.lo
    if p["mode"] == "pl":
        # Независимые случайные старты, три прохода по обеим координатам;
        # отрезки охватывают всю область, на каждое сечение до 50 оценок
        while B.left:
            x = rng.uniform(B.lo, B.hi)
            value = B.eval(x, "scout")
            for _ in range(p["line_passes"]):
                for axis in range(2):
                    if not B.left:
                        break
                    x, value, _, _ = line_search(B, x, value, axis, width[axis],
                        min(p["line_budget"], B.left), p["lipschitz_factor"], p["pilot"])
        B.snap("конец", [B.best_x])
        return B.result()
    # Состояние участка: точка, значение, радиусы. Разведчики начинают с общего радиуса
    sites = []
    for _ in range(min(n, B.left)):
        x = rng.uniform(B.lo, B.hi)
        sites.append([x, B.eval(x, "scout"), p["initial_radius"] * width])
    B.snap("начало", [s[0] for s in sites])
    thresholds = iter((0.33, 0.66))
    next_snapshot = next(thresholds, None)
    while B.left:
        sites.sort(key=lambda s: s[1])
        kept = sites[:min(m, len(sites))]
        for i, site in enumerate(kept):
            if not B.left:
                break
            center, val, radii = site
            old_val = val
            allowance = min(p["elite_budget"] if i < e else p["site_budget"], B.left)
            if p["mode"] == "hybrid":
                stop = B.nfe + allowance
                for axis in range(2):
                    remaining = stop - B.nfe
                    if remaining <= 0:
                        break
                    axis_allowance = remaining if axis == 1 else (remaining + 1)//2
                    center, val, slope, scale = line_search(
                        B, center, val, axis, radii[axis], axis_allowance,
                        p["lipschitz_factor"], p["pilot"])
                    # Относительный масштаб изменения f / оценка наклона имеет размер длины
                    if slope > 1e-12 and scale > 0:
                        target = scale / slope
                        radii[axis] = min(radii[axis], max(width[axis]*1e-6, target))
            else:
                for _ in range(allowance):
                    candidate = np.clip(center + rng.uniform(-radii, radii), B.lo, B.hi)
                    score = B.eval(candidate, "site")
                    if score < val:
                        center, val = candidate, score
            if val >= old_val:
                radii *= p["shrink"]
            site[:] = [center, val, radii]
        sites = kept
        for _ in range(n - len(kept)):
            if not B.left:
                break
            x = rng.uniform(B.lo, B.hi)
            sites.append([x, B.eval(x, "scout"), p["initial_radius"] * width])
        if next_snapshot is not None and B.nfe >= max_nfe * next_snapshot:
            B.snap("промежуточный этап", [s[0] for s in sites])
            next_snapshot = next(thresholds, None)
    B.snap("конец", [s[0] for s in sites])
    return B.result()

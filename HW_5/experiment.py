"""Воспроизводимые серии для этапов 7–9: python experiment.py --phase tune|main."""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import optimizer
from functions import get_function

ROOT = Path(__file__).resolve().parent
RESULTS, IMG = ROOT / 'results', ROOT / 'img'
METHODS = {'hybrid': 'Гибрид Bees + PL', 'bees': 'Bees', 'pl': 'PL по координатам'}
PARAMETERS = [1.2, 1.5, 2.0]
BUDGET = 10000


def one(tf, seed, mode, factor):
    calls = 0
    def counted(x):
        nonlocal calls
        calls += 1
        if calls > BUDGET:
            raise RuntimeError('Превышен бюджет')
        if np.any(x < tf.lower) or np.any(x > tf.upper):
            raise RuntimeError('Точка за пределами области')
        return tf(x)
    start = time.perf_counter()
    try:
        res = optimizer.optimize(counted, tf.bounds, max_nfe=BUDGET, seed=seed,
                                 mode=mode, lipschitz_factor=factor,
                                 constraints=tf.constraints)
        elapsed = time.perf_counter() - start
        x = res['x']
        value = tf(x)
        if calls != res['nfe'] or not np.isclose(value, res['f'], rtol=1e-10, atol=1e-12):
            raise RuntimeError('Несогласованный результат')
        error = tf.error(value)
        first = next((i for i, v in enumerate(res['history'], 1)
                      if tf.error(v) <= tf.eps), None)
        row = dict(function=tf.name, method=mode, seed=seed, factor=factor,
                   x1=x[0], x2=x[1], f=value, error=error,
                   success=int(error <= tf.eps and tf.is_feasible(x)), nfe=calls,
                   first_success_nfe=first, time_s=elapsed, failure='')
        return row, res
    except Exception as exc:
        return dict(function=tf.name, method=mode, seed=seed, factor=factor,
                    x1='', x2='', f='', error='', success=0, nfe=calls,
                    first_success_nfe='', time_s=time.perf_counter()-start,
                    failure=f'{type(exc).__name__}: {exc}'), None


def write_csv(name, rows):
    with (RESULTS / name).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def summary(rows):
    valid = [r for r in rows if not r['failure']]
    errors = np.array([max(float(r['error']), 1e-12) for r in valid])
    vals = np.array([float(r['f']) for r in valid])
    times = np.array([float(r['time_s']) for r in rows])
    logs = np.log10(errors)
    return dict(function=rows[0]['function'], method=rows[0]['method'],
                factor=rows[0]['factor'], runs=len(rows), failures=len(rows)-len(valid),
                success_rate=sum(r['success'] for r in rows)/len(rows),
                f_best=float(np.min(vals)) if len(vals) else '',
                f_median=float(np.median(vals)) if len(vals) else '',
                f_worst=float(np.max(vals)) if len(vals) else '',
                median_log_error=float(np.median(logs)) if len(logs) else '',
                iqr_log_error=float(np.percentile(logs, 75)-np.percentile(logs, 25)) if len(logs) else '',
                mean_time_s=float(np.mean(times)), median_time_s=float(np.median(times)),
                mean_nfe=float(np.mean([r['nfe'] for r in rows])))


def series(tf, mode, factor, seeds):
    rows=[]
    for seed in seeds:
        row, _ = one(tf, seed, mode, factor)
        rows.append(row)
    print(tf.name, mode, factor, summary(rows), flush=True)
    return rows


def plot_all(tf, result, rows, sensitivity):
    x1=np.linspace(*tf.bounds[0], 300); x2=np.linspace(*tf.bounds[1], 300)
    X,Y=np.meshgrid(x1,x2)
    Z=np.array([tf([x,y]) for x,y in zip(X.ravel(),Y.ravel())]).reshape(X.shape)
    fig=plt.figure(figsize=(7,5)); ax=fig.add_subplot(projection='3d')
    ax.plot_surface(X[::3,::3],Y[::3,::3],Z[::3,::3],cmap='viridis',linewidth=0)
    ax.set(xlabel='$x_1$', ylabel='$x_2$', zlabel='$f$', title='Поверхность Drop-wave')
    fig.tight_layout(); fig.savefig(IMG/'surface.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    cs=ax.contourf(X,Y,Z,levels=30,cmap='viridis'); fig.colorbar(cs,ax=ax,label='f')
    for i,(n,name,pts) in enumerate(result['snapshots']):
        ax.scatter(pts[:,0],pts[:,1],s=22,alpha=.75, label=f'{name}: NFE={n}',
                   marker=['o','s','^','D'][min(i,3)],edgecolors='white',linewidths=.3)
    traj=np.array([p for _,p in result['trajectory']]); ax.plot(traj[:,0],traj[:,1],'-',color='red',lw=1,label='улучшения рекорда')
    ax.plot(*result['x'],'r*',ms=12,label='результат'); ax.set(xlabel='$x_1$',ylabel='$x_2$',title='Drop-wave, seed=1')
    ax.legend(fontsize=7,loc='upper right'); fig.tight_layout(); fig.savefig(IMG/'contour.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); history=np.array(result['history'])
    error=np.maximum((history-tf.f_star)/max(1,abs(tf.f_star)),1e-12)
    ax.semilogy(np.arange(1,len(error)+1),error,label='лучшее решение')
    ax.axhline(tf.eps,color='red',ls=':',label='порог успеха')
    # Показываем реальные переходы в выбранных циклах, сохраняя читаемость графика.
    switches = [(n, phase) for n, phase in result['switches'] if n > 0]
    for phase, color, label in [('site', 'tab:purple', 'переход к методу ломаных'),
                                ('scout', 'tab:orange', 'переход к разведчикам')]:
        positions = [n for n, event in switches if event == phase]
        if len(positions) > 8:
            positions = [positions[i] for i in np.linspace(0, len(positions)-1, 8, dtype=int)]
        if positions:
            ax.vlines(positions, 0, 1, transform=ax.get_xaxis_transform(),
                      colors=color, linestyles='--', linewidth=.8, alpha=.7, label=label)
    ax.set(xlabel='Число вычислений функции',ylabel='Нормированная ошибка',title='Сходимость гибрида, seed=1\nПоказана часть переходов между методами')
    ax.grid(alpha=.3,which='both'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(IMG/'convergence.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    data=[[np.log10(max(r['error'],1e-12)) for r in rows if r['method']==m and not r['failure']] for m in METHODS]
    ax.boxplot(data); ax.set_xticks(range(1, len(METHODS) + 1), list(METHODS.values()))
    ax.axhline(np.log10(tf.eps),color='red',ls=':',label='порог успеха')
    ax.set(ylabel='lg нормированной ошибки',title='30 запусков, одинаковый бюджет'); ax.legend()
    fig.tight_layout(); fig.savefig(IMG/'boxplot.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); rates=[summary([r for r in sensitivity if r['factor']==f])['success_rate'] for f in PARAMETERS]
    ax.plot(PARAMETERS,rates,'o-'); ax.set(xlabel='Коэффициент оценки L',ylabel='Доля успехов',ylim=(-.05,1.05),title='Чувствительность: 30 запусков на значение')
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(IMG/'sensitivity.png',dpi=150); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--phase',choices=['tune','main'],required=True)
    a=parser.parse_args(); RESULTS.mkdir(exist_ok=True); IMG.mkdir(exist_ok=True)
    tf=get_function('drop_wave')
    if a.phase=='tune':
        one(tf,100,'hybrid',1.5)  # прогрев без учёта
        rows=[]
        for factor in PARAMETERS: rows += series(tf,'hybrid',factor,range(101,111))
        write_csv('tuning_runs.csv',rows)
        write_csv('tuning_summary.csv',[summary([r for r in rows if r['factor']==f]) for f in PARAMETERS])
        return
    config=json.loads((RESULTS/'experiment_config.json').read_text(encoding='utf-8'))
    factor=config['selected_lipschitz_factor']
    if factor != optimizer.DEFAULTS['lipschitz_factor']:
        raise RuntimeError('Конфигурация и параметры оптимизатора не совпадают')
    rows=[]; summaries=[]
    for mode in METHODS:
        one(tf,100,mode,factor)
        group=series(tf,mode,factor,range(1,31)); rows+=group; summaries.append(summary(group))
    write_csv('runs.csv',rows); write_csv('summary.csv',summaries)
    sensitivity=[]
    for factor_value in PARAMETERS:
        sensitivity+=series(tf,'hybrid',factor_value,range(201,231))
    write_csv('sensitivity_runs.csv',sensitivity)
    write_csv('sensitivity_summary.csv',[summary([r for r in sensitivity if r['factor']==f]) for f in PARAMETERS])
    shifted=[]
    for variant in ('drop_wave~42','drop_wave~73'):
        t=get_function(variant)
        one(t,100,'hybrid',factor)
        shifted+=series(t,'hybrid',factor,range(1,31))
    write_csv('shifted_runs.csv',shifted)
    write_csv('shifted_summary.csv',[summary([r for r in shifted if r['function']==v]) for v in ('drop_wave~42','drop_wave~73')])
    _, exemplar=one(tf,1,'hybrid',factor)
    if exemplar is None: raise RuntimeError('Не удалось получить данные для графиков')
    plot_all(tf,exemplar,rows,sensitivity)
    config.update(python=sys.version, platform=platform.platform(), numpy=np.__version__, matplotlib=matplotlib.__version__)
    (RESULTS/'experiment_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__': main()

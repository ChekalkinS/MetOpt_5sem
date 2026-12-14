"""Перестроить рисунки из сохранённых результатов: python demo.py.

Для новых серий: experiment.py --phase main;
"""
import csv
import json
from experiment import RESULTS, IMG, one, plot_all
from functions import get_function


def load_rows(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row['factor'] = float(row['factor'])
        row['success'] = int(row['success'])
        row['nfe'] = int(row['nfe'])
        row['time_s'] = float(row['time_s'])
        if not row['failure']:
            row['error'] = float(row['error'])
            row['f'] = float(row['f'])
    return rows


if __name__ == '__main__':
    tf = get_function('drop_wave')
    config = json.loads((RESULTS/'experiment_config.json').read_text(encoding='utf-8'))
    _, exemplar = one(tf, 1, 'hybrid', config['selected_lipschitz_factor'])
    if exemplar is None:
        raise RuntimeError('Не удалось воспроизвести показательную траекторию')
    IMG.mkdir(exist_ok=True)
    plot_all(tf, exemplar, load_rows('runs.csv'), load_rows('sensitivity_runs.csv'))
    print('Рисунки сохранены в img/')

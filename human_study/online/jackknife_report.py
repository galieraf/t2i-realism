"""Compute vote-weighted delete-one-cluster estimates from a frozen survey database.

Usage: python jackknife_report.py responses.sqlite3 output_directory
"""
import csv
import json
import math
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import t


def read_groups(database):
    groups = defaultdict(list)
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro&immutable=1', uri=True) as db:
        for browser, state, assignments in db.execute('SELECT participant, state, assignments FROM attempts'):
            state, assignments = json.loads(state), json.loads(assignments)
            if not state['completedAt']:
                continue
            attention = next(a for a in assignments if a['criterion'] == 'attention')
            answers = state['answers']
            if answers[attention['id']]['choice'] != attention['expected']:
                continue
            for a in assignments:
                criterion = a['criterion']
                if criterion == 'attention':
                    continue
                generator, modifier, pair = a['generator'], a['modifier'], a['pair_id']
                choice = answers[a['id']]['choice']
                if choice not in ('A', 'B') or a['target_side'] not in ('A', 'B'):
                    raise ValueError('Invalid side for completed trial')
                vote = (browser, pair, int(choice == a['target_side']))
                keys = [('', '', ''), (generator, '', ''), (generator, modifier, ''),
                        (generator, modifier, pair)]
                if criterion == 'real_photo':
                    keys.append(('', modifier, ''))
                for key in keys:
                    groups[(criterion, *key)].append(vote)
    return groups


def jackknife(votes, index, positive):
    groups = defaultdict(list)
    for vote in votes:
        groups[vote[index]].append(vote[2])
    k, n = len(groups), len(votes)
    if k < 2:
        return [k] + [''] * 6
    estimates = [100 * (positive - sum(values)) / (n - len(values)) for values in groups.values()]
    center = 100 * positive / n
    se = statistics.stdev(estimates) * (k - 1) / math.sqrt(k)
    margin = t.ppf(.975, k - 1) * se
    low, high = min(estimates), max(estimates)
    # All-identical cluster estimates cannot support a variance-based interval.
    bounds = [max(0, center - margin), min(100, center + margin)] if se else ['', '']
    return [k, *bounds, se, low, high, max(abs(low - center), abs(high - center))]


def main(database, output):
    output.mkdir(parents=True, exist_ok=True)
    groups = read_groups(database)
    columns = ['criterion', 'generator', 'modifier', 'pair_id', 'positive', 'votes', 'percent']
    for prefix in ('browser', 'pair'):
        columns.extend(prefix + '_' + s for s in
                       ('count', 'ci95_low', 'ci95_high', 'se_pp', 'loo_min', 'loo_max', 'max_shift_pp'))
    for per_pair, name in [(False, 'summary'), (True, 'individual_pairs')]:
        with (output / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for key, votes in sorted(groups.items()):
                if bool(key[-1]) != per_pair:
                    continue
                positive = sum(v[2] for v in votes)
                values = [100 * positive / len(votes)]
                for index in (0, 1):
                    values.extend(jackknife(votes, index, positive))
                writer.writerow([*key, positive, len(votes),
                                 *(round(v, 5) if isinstance(v, float) else v for v in values)])


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))

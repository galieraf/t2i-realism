"""Inspect an immutable CGI snapshot via a private local copy. Python >=3.5.

Use only with SnapshotStudy's published files, not with a live SQLite database.
No answers, cookies or browser credentials are printed or changed.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile


def inspect_snapshot(source):
    source = Path(source)
    if not source.is_file():
        raise ValueError('Snapshot does not exist: ' + str(source))
    # Published CGI snapshots never change in place; opening one inode and
    # copying it remains consistent even if the gateway publishes a replacement.
    with tempfile.TemporaryDirectory(prefix='study-inspect-', dir='/tmp') as temp:
        copy = Path(temp) / 'snapshot.sqlite3'
        shutil.copyfile(str(source), str(copy))
        db = sqlite3.connect(str(copy))
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA query_only=ON')
            integrity = [r[0] for r in db.execute('PRAGMA integrity_check')]
            if integrity != ['ok']:
                raise ValueError('SQLite integrity check failed: ' + '; '.join(integrity))
            participants = set(r[0] for r in db.execute('SELECT id FROM participants'))
            manifests = set(r[0] for r in db.execute('SELECT hash FROM manifests'))
            attempts = list(db.execute('SELECT * FROM attempts ORDER BY created, id'))
            events = {}
            for event in db.execute('SELECT * FROM events ORDER BY attempt, revision'):
                events.setdefault(event['attempt'], []).append(event)
            rows = []
            problems = []
            for a in attempts:
                state = json.loads(a['state'])
                assignments = json.loads(a['assignments'])
                answers = state['answers']
                identifiers = set(t['id'] for t in assignments)
                history = events.get(a['id'], [])
                issues = []
                if a['participant'] not in participants or a['manifest_hash'] not in manifests:
                    issues.append('missing participant/manifest')
                criteria = Counter(t['criterion'] for t in assignments)
                if len(identifiers) != 10 or criteria != Counter(quality=4, correspondence=3, real_photo=2, attention=1):
                    issues.append('unexpected assignment')
                if not set(answers).issubset(identifiers) or any(v.get('choice') not in ('A', 'B') for v in answers.values()):
                    issues.append('invalid answer membership/value')
                # Participants can reopen tasks after finishing; view is current
                # navigation, not completion status. completedAt remains set.
                if state['completedAt'] and len(answers) != 10:
                    issues.append('completion is inconsistent')
                if [e['revision'] for e in history] != list(range(1, a['revision'] + 1)):
                    issues.append('revision history has gaps')
                if history and json.loads(history[-1]['payload'])['state'] != state:
                    issues.append('latest event differs from saved state')
                if issues:
                    problems.append({'attempt': a['id'], 'issues': issues})
                checks = [t for t in assignments if t['criterion'] == 'attention']
                attention = 'unanswered'
                if checks and checks[0]['id'] in answers:
                    check = checks[0]
                    attention = 'pass' if answers[check['id']]['choice'] == check['expected'] else 'fail'
                versions = sorted(set(json.loads(e['payload']).get('instructionVersion', 'unversioned') for e in history))
                rows.append({'id': a['id'], 'participant': a['participant'], 'attempt_number': a['number'],
                             'answers': len(answers), 'completed': bool(state['completedAt']),
                             'revision': a['revision'], 'last_saved_utc': a['updated'],
                             'attention': attention, 'image_errors': sum(bool(v) for v in state['imageErrors'].values()),
                             'feedback': bool(state['feedback']), 'instructions': versions})
            if set(events) - set(a['id'] for a in attempts):
                problems.append({'attempt': 'unknown', 'issues': ['events refer to a missing attempt']})
            return {'integrity': 'ok', 'attempts': rows, 'problems': problems,
                    'browser_ids': len(participants),
                    'completed': sum(r['completed'] for r in rows),
                    'completed_browser_ids': len(set(r['participant'] for r in rows if r['completed'])),
                    'saved_events': sum(len(v) for v in events.values())}
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    args = parser.parse_args()
    try:
        report = inspect_snapshot(args.database)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError) as exc:
        parser.exit(1, 'Inspection failed: ' + str(exc) + '\n')
    print('SQLite integrity: OK')
    print('Browser IDs: {browser_ids}; completed browser IDs: {completed_browser_ids}'.format(**report))
    print('Attempts: {}; completed: {}; saved events: {}'.format(len(report['attempts']), report['completed'], report['saved_events']))
    print('Saved state/history checks: ' + ('OK' if not report['problems'] else 'FAILED'))
    for row in report['attempts']:
        print('\nAttempt {} | browser {} | round {}'.format(row['id'][:8], row['participant'][:8], row['attempt_number']))
        print('  Answers: {}/10 | {} | revision {}'.format(row['answers'], 'COMPLETE' if row['completed'] else 'unfinished', row['revision']))
        print('  Last saved (UTC): ' + row['last_saved_utc'])
        print('  Attention: {} | image errors: {} | feedback: {}'.format(row['attention'], row['image_errors'], 'yes' if row['feedback'] else 'no'))
        print('  Instructions: ' + (', '.join(row['instructions']) or 'no saved events'))
    for problem in report['problems']:
        print('PROBLEM {}: {}'.format(problem['attempt'][:8], '; '.join(problem['issues'])))
    print('\nBrowser IDs are not verified people. Attention failures do not automatically exclude attempts.')
    if report['problems']:
        parser.exit(1)


if __name__ == '__main__':
    main()

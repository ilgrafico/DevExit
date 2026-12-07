"""Estrazione Git e GitHub separata: dati grezzi prima della risoluzione identità."""
from __future__ import annotations

import base64
import collections
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlparse, parse_qs
from .common import UTC, dt, iso, load, dump, sha, user_key, bot, log
from .github import GitHub


def git(*args):
    executable = os.environ.get('GIT_PYTHON_GIT_EXECUTABLE') or shutil.which('git')
    if not executable:
        raise RuntimeError('Git non trovato. Installa Git for Windows e riapri PowerShell.')
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never')
    # Credenziali solo nell'ambiente del processo figlio; URL e .git/config rimangono puliti.
    token = os.environ.get('GITHUB_TOKEN', '')
    encoded = base64.b64encode(('x-access-token:' + token).encode()).decode() if token else ''
    for key in list(env):
        if key.startswith(('GIT_TRACE', 'GIT_CONFIG_KEY_', 'GIT_CONFIG_VALUE_')) or key == 'GIT_CURL_VERBOSE':
            env.pop(key)
    env['GIT_CONFIG_COUNT'] = '2' if token else '1'
    env['GIT_CONFIG_KEY_0'] = 'credential.helper'
    env['GIT_CONFIG_VALUE_0'] = ''
    if token:
        env['GIT_CONFIG_KEY_1'] = 'http.https://github.com/.extraHeader'
        env['GIT_CONFIG_VALUE_1'] = 'Authorization: Basic ' + encoded
    result = subprocess.run([executable, *map(str, args)], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', env=env)
    if result.returncode:
        message = result.stderr[-1600:]
        for secret in (token, encoded):
            if secret:
                message = message.replace(secret, '[credenziale rimossa]')
        raise RuntimeError('Git: ' + message.strip())
    return result.stdout.strip()


def api_for(experiment):
    return GitHub(experiment.cache / 'github', max_pages=0,
                  request_budget=experiment.config['request_budget'])


def collect_commits(experiment):
    from pydriller import Repository
    repo = experiment.config['repository']
    until = dt(experiment.config['observed_until'])
    api = api_for(experiment)
    base = '/repos/' + repo
    info, _ = api.get(base)
    canonical = info['full_name']
    if canonical.casefold() != repo.casefold():
        raise ValueError(f'Repository rinominato/trasferito: prepara un nuovo esperimento con {canonical}.')
    branch = info['default_branch']
    # Anche una ripresa usa la stessa risposta API in cache, quindi lo stesso SHA.
    head_info, _ = api.get(base + '/commits/' + quote(branch, safe=''))
    head = head_info['sha']
    local = experiment.cache / 'git'
    remote = 'https://github.com/' + repo + '.git'
    if local.exists():
        if git('-C', local, 'remote', 'get-url', 'origin') != remote:
            raise ValueError('La copia Git appartiene a un repository diverso.')
        git('-C', local, 'fetch', 'origin', branch)
    else:
        log('Scarico la cronologia Git completa del ramo principale...')
        git('clone', '--no-checkout', '--single-branch', '--branch', branch, remote, local)
    git('-C', local, 'cat-file', '-e', head + '^{commit}')
    if git('-C', local, 'rev-parse', '--is-shallow-repository') == 'true':
        raise ValueError('Cronologia Git incompleta (shallow): impossibile misurare le assenze.')
    raw_path = experiment.cache / 'commits_pydriller.json'
    if raw_path.exists():
        commits = load(raw_path)
    else:
        commits = []
        for c in Repository(str(local), only_in_branch=head).traverse_commits():
            if c.committer_date.astimezone(UTC) > until:
                continue
            commits.append({'sha': c.hash, 'at': iso(c.committer_date), 'author_at': iso(c.author_date),
                            'author_name': c.author.name, 'author_email': (c.author.email or '').strip().casefold(),
                            'merge': c.merge, 'url': f'https://github.com/{repo}/commit/{c.hash}'})
            if len(commits) % 1000 == 0:
                log(f'Commit estratti: {len(commits)}')
        dump(raw_path, commits)
    log('Associo gli SHA agli account GitHub...')
    accounts = {}
    for item in api.pages(base + '/commits', {'sha': head}):
        # Identità apprese esclusivamente dai commit entro T.
        at = item.get('commit', {}).get('committer', {}).get('date')
        if at and dt(at) <= until:
            accounts[item['sha']] = {'user': item.get('author'),
                'email': (item.get('commit', {}).get('author', {}).get('email') or '').strip().casefold()}
    meta = {'repository': repo, 'observed_until': iso(until), 'head_sha': head,
            'branch': branch, 'private': bool(info.get('private')), 'repo_archived': bool(info.get('archived')),
            'collected_at': iso(datetime.now(UTC)), 'complete': not api.truncated,
            'network_requests': api.requests, 'cache_hits': api.hits,
            'time_basis': 'committer_date, non data di push; solo storia raggiungibile dallo SHA congelato'}
    experiment.save(1, {'schema': 1, 'meta': meta, 'commits': commits, 'accounts': accounts})


def thread_number(url):
    match = re.search(r'/(?:issues|pulls)/(\d+)(?:/|$)', urlparse(url or '').path)
    return int(match.group(1)) if match else None


def collect_discussions(experiment):
    commit_data = experiment.read(1)
    until = dt(experiment.config['observed_until'])
    base = '/repos/' + experiment.config['repository']
    api = api_for(experiment)
    messages, pulls_by_number = {}, {}
    def add(item, kind, field='created_at', number=None):
        at = item.get(field)
        if not at or dt(at) > until:
            return
        text = item.get('body') or ''
        if kind in ('issue', 'pull_request'):
            text = (item.get('title') or '') + '\n' + text
        key = f"{kind}:{item['id']}"
        messages[key] = {'id': key, 'user': item.get('user'), 'at': iso(dt(at)),
                         'updated_at': item.get('updated_at'), 'kind': kind, 'text': text,
                         'url': item.get('html_url', ''), 'thread_number': number,
                         'historical_text_available': not item.get('updated_at') or dt(item['updated_at']) <= until}
    log('Raccolgo issue e pull request, comprese quelle chiuse...')
    for item in api.pages(base + '/issues', {'state': 'all', 'sort': 'created', 'direction': 'asc'}):
        if 'pull_request' not in item:
            add(item, 'issue', number=item['number'])
    for item in api.pages(base + '/pulls', {'state': 'all', 'sort': 'created', 'direction': 'asc'}):
        if dt(item['created_at']) > until:
            continue
        number = item['number']
        add(item, 'pull_request', number=number)
        # Date successive a T restano censurate, senza trasformare lo stato futuro in una feature.
        def observed(field):
            value = item.get(field)
            return value if value and dt(value) <= until else None
        pulls_by_number[number] = {'number': number, 'user': item.get('user'), 'created_at': item['created_at'],
                      'closed_at': observed('closed_at'), 'merged_at': observed('merged_at'),
                      'url': item.get('html_url', ''), 'state_at_cutoff_uncertain': bool(item.get('updated_at') and dt(item['updated_at']) > until)}
    for item in api.pages(base + '/issues/comments', {'sort': 'created', 'direction': 'asc'}):
        add(item, 'issue_comment', number=thread_number(item.get('issue_url')))
    for item in api.pages(base + '/pulls/comments', {'sort': 'created', 'direction': 'asc'}):
        add(item, 'review_comment', number=thread_number(item.get('pull_request_url')))
    pulls = list(pulls_by_number.values())
    review_gaps = []
    access_checked = False
    for i, pr in enumerate(pulls):
        if i % 100 == 0:
            log(f"Review delle pull request: {i}/{len(pulls)}")
        endpoint = f"{base}/pulls/{pr['number']}/reviews"
        for attempt in range(3):
            try:
                for item in api.pages(endpoint):
                    add(item, 'review', 'submitted_at', pr['number'])
                pr['review_collection'] = 'complete'
                break
            except RuntimeError as exc:
                error = exc.__cause__
                failed = urlparse(error.url) if isinstance(error, HTTPError) else None
                # Non tollerare 404 globali, errori di permessi/quota o JSON.
                if (not isinstance(error, HTTPError) or error.code != 404
                        or failed.scheme != 'https' or failed.netloc != 'api.github.com'
                        or failed.path != endpoint):
                    raise
                if not access_checked:
                    # Verifica attuale dei permessi senza sovrascrivere lo snapshot.
                    api.get(base, use_cache=False)
                    access_checked = True
                if attempt < 2:
                    delay = 2 ** (attempt + 1)
                    log(f"Review PR #{pr['number']}: HTTP 404, riprovo tra {delay} secondi ({attempt + 2}/3).")
                    time.sleep(delay)
                    continue
                query = parse_qs(failed.query)
                page = query.get('page', ['1'])[0]
                gap = {'pr_number': pr['number'], 'endpoint': error.url, 'http_status': 404,
                       'failed_page': int(page) if page.isdigit() else None,
                       'recorded_at': iso(datetime.now(UTC)), 'possible_start': pr['created_at'],
                       'possible_end': iso(until), 'unknown_reviewers': True, 'html_url': pr['url']}
                review_gaps.append(gap)
                pr['review_collection'] = 'unavailable'
                log(f"Review PR #{pr['number']} non recuperabili: lacuna registrata; continuo con le altre PR.")
    complete_prs = sum(pr.get('review_collection') == 'complete' for pr in pulls)
    meta = {'repository': experiment.config['repository'], 'observed_until': iso(until),
            'collected_at': iso(datetime.now(UTC)), 'complete': not api.truncated and not review_gaps,
            'complete_except_missing_reviews': not api.truncated,
            'reviews': 'all' if not review_gaps else 'partial_with_explicit_gaps',
            'review_gaps': review_gaps, 'truncated_endpoints': api.truncated,
            'review_coverage': {'pull_requests_total': len(pulls), 'pull_requests_complete': complete_prs,
                              'pull_requests_with_gaps': len(review_gaps),
                              'known_reviews': sum(m['kind'] == 'review' for m in messages.values()),
                              'missing_reviews': None if review_gaps else 0},
            'network_requests': api.requests, 'cache_hits': api.hits}
    experiment.save(2, {'schema': 1, 'meta': meta, 'messages': list(messages.values()), 'pull_requests': pulls})


def resolve_identities(experiment):
    raw = experiment.read(1)
    discussion = experiment.read(2)
    actors, emails = {}, collections.defaultdict(dict)
    for entry in raw['accounts'].values():
        key = user_key(entry.get('user'))
        if key and entry['email']:
            emails[entry['email']][key] = entry['user']
    def register(user):
        key = user_key(user)
        if key:
            actors.setdefault(key, {'id': key, 'login': user.get('login', ''), 'bot': bot(user),
                                    'identity': 'github_user_id', 'author_names': []})
        return key
    commits, messages, pulls = [], [], []
    unknown, deleted = 0, 0
    for original in raw['commits']:
        c = dict(original)
        email = c.pop('author_email')
        user = raw['accounts'].get(c['sha'], {}).get('user')
        if not user and len(emails[email]) == 1:
            user = next(iter(emails[email].values()))
        key = register(user)
        if not key:
            key = 'unresolved:' + sha((email or 'missing:' + c['sha']).encode())[:20]
            actors.setdefault(key, {'id': key, 'login': '', 'identity': 'unresolved',
                                    'bot': email.endswith('[bot]@users.noreply.github.com'), 'author_names': []})
            unknown += 1
        if c.get('author_name') and c['author_name'] not in actors[key]['author_names']:
            actors[key]['author_names'].append(c['author_name'])
        c['actor'] = key
        commits.append(c)
    for original in discussion['messages']:
        m = dict(original)
        key = register(m.pop('user', None))
        if not key:
            deleted += 1
            # Manteniamo l'interazione ignota: scartarla farebbe apparire una PR ignorata.
            key = 'deleted:' + m['id']
            actors[key] = {'id': key, 'login': '', 'identity': 'deleted', 'bot': False, 'author_names': []}
        m['actor'] = key
        messages.append(m)
    for original in discussion['pull_requests']:
        pr = dict(original)
        key = register(pr.pop('user', None))
        if key:
            pr['actor'] = key
            pulls.append(pr)
    meta = dict(raw['meta'], collected_at=discussion['meta']['collected_at'],
                complete_in_declared_scope=raw['meta']['complete'] and discussion['meta']['complete'],
                complete_except_missing_reviews=raw['meta']['complete'] and discussion['meta'].get('complete_except_missing_reviews', discussion['meta']['complete']),
                review_gaps=discussion['meta'].get('review_gaps', []),
                review_coverage=discussion['meta'].get('review_coverage', {}),
                unresolved_commits=unknown, deleted_user_artifacts=deleted,
                reviews=discussion['meta'].get('reviews', 'all'), scope='Commit ramo principale; issue, PR, commenti e review visibili al token',
                excluded_channels=['Discussions', 'mailing list', 'JIRA', 'commit comments',
                                   'reactions', 'notification/review-request history', 'coauthor trailers',
                                   'unmerged commits', 'deleted/inaccessible artifacts'],
                historical_limit='Testi modificati dopo T esclusi; riaperture PR e notifiche non ricostruite')
    experiment.save(3, {'schema': 1, 'meta': meta, 'actors': actors, 'commits': commits,
                        'messages': messages, 'pull_requests': pulls})

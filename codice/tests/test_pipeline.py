"""Verifiche dei contratti, del token e della combinazione; nessuna rete reale."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit import collection
from ragequit.common import DAY, dt, iso, dump, fingerprint, load
from ragequit.configuration import parameters
from ragequit.classification import classify_dataset, text_heuristics
from ragequit.temporal import analyze_temporal
from ragequit.social import analyze_social
from ragequit.runtime import Experiment, code_hash, package_versions


def data_fixture():
    until = dt('2026-10-01T00:00:00Z')
    actors = {f'gh:{n}': {'id': f'gh:{n}', 'login': f'author{n}', 'identity': 'github_user_id', 'bot': False} for n in (1, 2)}
    commits = [{'sha': str(n), 'actor': 'gh:1', 'at': iso(until-DAY*(120+7*n))} for n in range(25)]
    commits.append({'sha': 'project-active', 'actor': 'gh:2', 'at': iso(until-DAY)})
    messages = [{'id': 'review:1', 'actor': 'gh:1', 'at': iso(until-DAY*120), 'kind': 'review',
                 'text': 'I strongly disagree with this awful decision.', 'sentiment_status': 'ok',
                 'p_negative': .8, 'url': 'https://github.com/o/r/pull/1', 'thread_number': 1}]
    return {'meta': {'repository': 'o/r', 'observed_until': iso(until), 'collected_at': iso(until),
                     'complete_in_declared_scope': True, 'repo_archived': False},
            'actors': actors, 'commits': commits, 'messages': messages,
            'pull_requests': [{'number': 1, 'actor': 'gh:1', 'created_at': iso(until-DAY*125)}]}


class ClassificationTests(unittest.TestCase):
    def classify(self, data):
        p = parameters()
        return classify_dataset(data, analyze_temporal(data, p), data['messages'], p, analyze_social(data, p))

    def test_integration_fingerprint_and_retrospective_result(self):
        row = self.classify(data_fixture())[0]
        self.assertEqual(row['classification'], 'candidato_abbandono_con_segnali_negativi')
        self.assertEqual(set(row['heuristics']), {'H1','H2','H3','H4','H5','H6','H7'})
        self.assertIn('Non è una probabilità', row['scoring_explanation'])

    def test_missing_last_sentiment_does_not_use_older_negative(self):
        data = data_fixture()
        last = dict(data['messages'][0], id='review:2', at=iso(dt(data['messages'][0]['at'])+DAY), sentiment_status='too_short', text='bad')
        last.pop('p_negative')
        data['messages'].append(last)
        row = self.classify(data)[0]
        self.assertFalse(row['heuristics']['H3']['available'])
        self.assertEqual(row['classification'], 'inattivo_causa_non_determinabile')

    def test_unscored_or_partial_does_not_generate_a_score(self):
        data = data_fixture()
        data['meta']['complete_in_declared_scope'] = False
        row = self.classify(data)[0]
        self.assertEqual(row['classification'], 'non_valutabile_raccolta_parziale')
        self.assertIsNone(row['heuristic_compliance_percent'])

    def test_later_activity_prevents_retrospective_exit(self):
        data = data_fixture()
        data['messages'].append(dict(data['messages'][0], id='review:recent', at=data['meta']['observed_until']))
        self.assertEqual(self.classify(data)[0]['classification'], 'attivo_in_altre_attivita')

    def test_future_text_ignored(self):
        data = data_fixture()
        p = parameters()
        future = dict(data['messages'][0], id='future', at=iso(dt(data['meta']['observed_until'])+DAY))
        data['messages'].append(future)
        result = classify_dataset(data, analyze_temporal(data,p), data['messages'][:-1], p, analyze_social(data,p))
        self.assertTrue(result[0]['heuristics']['H3']['triggered'])

    def test_changed_temporal_dataset_rejected(self):
        data = data_fixture(); p = parameters(); temporal = analyze_temporal(data, p)
        data['meta']['repository'] = 'o/other'
        with self.assertRaisesRegex(ValueError, 'dati o parametri'):
            classify_dataset(data, temporal, data['messages'], p, analyze_social(data,p))

    def test_constant_negative_is_not_deterioration(self):
        data = data_fixture(); p = parameters(); until=dt(data['meta']['observed_until'])
        messages=[dict(data['messages'][0], id=str(i), at=iso(until-DAY*(9-i))) for i in range(9)]
        h3,h4,_=text_heuristics(messages, {'inactive':False},p,until,{1})
        self.assertTrue(h3['triggered']); self.assertFalse(h4['triggered'])

    def test_deteriorating_sequence_detected(self):
        data=data_fixture(); p=parameters(); until=dt(data['meta']['observed_until'])
        messages=[dict(data['messages'][0], id=str(i), at=iso(until-DAY*(9-i)),p_negative=(.1,.4,.8)[i//3]) for i in range(9)]
        _,h4,_=text_heuristics(messages, {'inactive':False},p,until,{1})
        self.assertTrue(h4['triggered'])

    def test_inconsistent_negative_final_block_not_stable(self):
        data=data_fixture(); p=parameters(); until=dt(data['meta']['observed_until'])
        values=[.1]*3+[.2]*3+[1,.1,1]
        messages=[dict(data['messages'][0], id=str(i), at=iso(until-DAY*(9-i)),p_negative=value) for i,value in enumerate(values)]
        self.assertFalse(text_heuristics(messages, {'inactive':False},p,until,{1})[1]['triggered'])

    def test_missing_temporal_actor_is_rejected(self):
        data=data_fixture(); p=parameters(); temporal=analyze_temporal(data,p)
        temporal['authors'].pop('gh:2')
        with self.assertRaisesRegex(ValueError,'insieme degli autori'):
            classify_dataset(data,temporal,data['messages'],p,analyze_social(data,p))

    def test_duplicate_sentiment_ids_are_rejected(self):
        data=data_fixture(); p=parameters()
        with self.assertRaisesRegex(ValueError,'esattamente'):
            classify_dataset(data,analyze_temporal(data,p),data['messages']*2,p,analyze_social(data,p))


class CollectionTests(unittest.TestCase):
    def test_private_git_token_not_in_args_and_errors_redacted(self):
        token='test-secret-value'
        with patch.dict(os.environ, {'GITHUB_TOKEN':token}), patch.object(collection.shutil,'which',return_value='git'), patch.object(collection.subprocess,'run') as run:
            run.return_value=SimpleNamespace(returncode=1,stderr='error '+token,stdout='')
            with self.assertRaises(RuntimeError) as error:
                collection.git('clone','https://github.com/o/private.git','local')
            self.assertNotIn(token,str(error.exception))
            self.assertNotIn(token,' '.join(run.call_args.args[0]))
            self.assertNotIn('@github.com', ' '.join(run.call_args.args[0]))
            env=run.call_args.kwargs['env']
            self.assertTrue(env['GIT_CONFIG_VALUE_1'].startswith('Authorization: Basic '))
            self.assertEqual(env['GIT_CONFIG_VALUE_0'],'')

    def test_full_discussion_collection_preserves_threads_and_review_activity(self):
        until='2026-10-01T00:00:00Z'
        class API:
            requests=0; hits=0; truncated=[]
            def pages(self,path,params=None):
                base={'id':3,'number':7,'user':{'id':1,'login':'alice'},'created_at':'2026-09-01T00:00:00Z','html_url':'https://github.com/o/r/pull/7','body':'Hello team this change needs a review'}
                if path.endswith('/issues'): return [dict(base,pull_request={})]
                if path.endswith('/pulls'): return [dict(base,closed_at='2026-10-02T00:00:00Z',merged_at='2026-10-02T00:00:00Z')]*2
                if path.endswith('/issues/comments'): return [dict(base,id=4,issue_url='https://api.github.com/repos/o/r/issues/7')]
                if path.endswith('/pulls/comments'): return []
                if path.endswith('/reviews'): return [dict(base,id=5,submitted_at='2026-09-15T00:00:00Z',body='')]
                raise AssertionError(path)
        class E:
            config={'repository':'o/r','observed_until':until}
            def read(self,n): return {}
            def save(self,n,data): self.saved=data
        e=E()
        with patch.object(collection,'api_for',return_value=API()): collection.collect_discussions(e)
        self.assertEqual({m['kind'] for m in e.saved['messages']},{'pull_request','issue_comment','review'})
        self.assertTrue(all(m['thread_number']==7 for m in e.saved['messages']))
        self.assertIsNone(e.saved['pull_requests'][0]['merged_at'])
        self.assertIsNone(e.saved['pull_requests'][0]['closed_at'])
        self.assertEqual(len(e.saved['pull_requests']),1)

    def test_commit_collection_accepts_private_repo_and_pins_head(self):
        user={'id':1,'login':'alice'}
        class API:
            requests=0; hits=0; truncated=[]
            def get(self,path):
                return ({'full_name':'o/private','default_branch':'main','private':True} if path.endswith('/private') else {'sha':'a'*40}),None
            def pages(self,path,params):
                self.params=params
                return [{'sha':'b'*40,'author':user,'commit':{'committer':{'date':'2026-01-01T00:00:00Z'},'author':{'email':'alice@example.com'}}}]
        class Repo:
            def __init__(self,path,only_in_branch):
                self.head=only_in_branch
                assert only_in_branch=='a'*40
            def traverse_commits(self):
                return [SimpleNamespace(hash='b'*40,committer_date=dt('2026-01-01T00:00:00Z'),author_date=dt('2026-01-01T00:00:00Z'),author=SimpleNamespace(name='Alice',email='alice@example.com'),merge=False)]
        class E:
            config={'repository':'o/private','observed_until':'2026-10-01T00:00:00Z'}
            def save(self,n,data): self.saved=data
        e=E()
        with tempfile.TemporaryDirectory() as directory:
            e.cache=Path(directory)
            with patch.object(collection,'api_for',return_value=API()), patch.object(collection,'git',return_value='false'), patch('pydriller.Repository',Repo):
                collection.collect_commits(e)
        self.assertTrue(e.saved['meta']['private'])
        self.assertEqual(e.saved['meta']['head_sha'],'a'*40)
        self.assertEqual(e.saved['commits'][0]['author_name'],'Alice')

    def test_email_conflict_not_fuzzy_merged(self):
        raw={'meta':{'complete':True},'accounts':{
            'a':{'user':{'id':1,'login':'same'},'email':'shared@example.com'},
            'b':{'user':{'id':2,'login':'same'},'email':'shared@example.com'}},
            'commits':[{'sha':'unmapped','author_email':'shared@example.com','author_name':'Same Name','at':'2026-01-01T00:00:00Z'}]}
        discussion={'meta':{'complete':True,'collected_at':'2026-10-01T00:00:00Z'},'messages':[],'pull_requests':[]}
        class E:
            def read(self,n): return raw if n==1 else discussion
            def save(self,n,value): self.saved=value
        e=E(); collection.resolve_identities(e)
        self.assertTrue(e.saved['commits'][0]['actor'].startswith('unresolved:'))


class RuntimeTests(unittest.TestCase):
    def test_social_step_depends_on_temporal_only_in_new_method(self):
        from ragequit import common
        self.addCleanup(setattr, common, 'LOG_FILE', None)
        for method, expected in (('1.4.0', True), ('1.5.0', False)):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                dump(root/'esperimento.json', {'schema':1, 'code_sha256':code_hash(),
                     'packages':package_versions(), 'parameters':parameters(), 'method_version':method})
                e=Experiment(root)
                for stage in (1,2,3,4,6):
                    e.save(stage, {'value': stage})
                self.assertTrue(e.valid(6))
                e.save(4, {'value': 'changed temporal reference'})
                self.assertEqual(e.valid(6), expected)

    def test_changed_upstream_invalidates_results(self):
        from ragequit import common
        self.addCleanup(setattr, common, 'LOG_FILE', None)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            dump(root/'esperimento.json',{'schema':1,'code_sha256':code_hash(),'packages':package_versions(),'parameters':parameters()})
            e=Experiment(root)
            e.save(1, {'value':1})
            e.save(2, {'value':2})
            self.assertTrue(e.valid(2))
            dump(e.artifact(1), {'value':'changed'})
            self.assertFalse(e.valid(2))
            with self.assertRaisesRegex(ValueError, 'mancante o modificato'): e.signature(3)

    def test_parameter_typos_and_nonfinite_values_rejected(self):
        for values in ({'typo':1},{'trend_delta':float('nan')},{'social_overload_ratio':1},{'trend_messages':8}):
            with self.assertRaises(ValueError): parameters(values)


if __name__=='__main__': unittest.main()

"""Derivazione del metodo e ripresa senza alterare l’osservazione originale."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit import common, derivation, runtime


class DerivationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'ragequit').mkdir()
        (self.root / '00_prepara_esperimento.py').write_text('original setup\n')
        (self.root / 'ragequit' / 'rules.py').write_text('original rules\n')
        self.enterContext(patch.object(runtime, 'ROOT', self.root))
        self.enterContext(patch.object(runtime, 'package_versions', return_value={'test-runtime': '1'}))
        self.enterContext(patch.object(derivation, 'package_versions', return_value={'test-runtime': '1'}))
        self.enterContext(patch.object(runtime, 'log'))
        self.enterContext(patch.object(derivation, 'log'))
        previous_log = common.LOG_FILE
        self.addCleanup(setattr, common, 'LOG_FILE', previous_log)
        common.LOG_FILE = None
        original_hash = runtime.freeze_sources()
        self.parent = self.root / 'esperimenti' / 'owner_repo'
        common.dump(self.parent / 'esperimento.json', {
            'schema': 1, 'repository': 'owner/repo', 'observed_until': '2026-10-07T12:00:00Z',
            'created_at': '2026-10-07T12:00:00Z', 'parameters': {'recent_days': 30},
            'request_budget': 4500, 'code_sha256': original_hash,
            'packages': {'test-runtime': '1'}, 'method_version': '1.1.0', 'method': 'old method',
            'sentiment_backend': 'codebert_se_pretrained', 'model_dir': str(self.root / 'models'),
            'model_id': 'verified/model', 'model_revision': 'pinned-revision',
            'score_interpretation': 'indicator coverage'})
        parent = runtime.Experiment(self.parent)
        parent.save(1, {'commits': [{'sha': 'a', 'author': 'developer'}]})
        common.dump(parent.cache / 'cached-review.json', {'body': 'cached'})
        (self.parent / 'esecuzione.log').write_text('original log\n')
        (self.parent / 'annotazioni_manuali.csv').write_text('developer,result\n')
        common.LOG_FILE = None
        (self.root / 'ragequit' / 'rules.py').write_text('new rules\n')

    def parent_experiment(self):
        return runtime.Experiment(self.parent, source_root=runtime.sources_for_experiment(self.parent), read_only=True)

    def snapshot(self, directory):
        return {str(path.relative_to(directory)): path.read_bytes()
                for path in directory.rglob('*') if path.is_file()}

    def test_derivation_preserves_parent_and_verified_commits(self):
        before = self.snapshot(self.parent)
        old = self.parent_experiment()
        sentinel = self.root / 'other.log'
        common.LOG_FILE = sentinel
        result = derivation.upgrade_output(self.parent)
        self.assertEqual(result.name, 'owner_repo_metodo15')
        self.assertEqual(self.snapshot(self.parent), before)
        self.assertEqual(common.LOG_FILE, sentinel)
        child = runtime.Experiment(result, read_only=True)
        self.assertTrue(child.valid(1))
        self.assertFalse(child.valid(2))
        self.assertEqual(child.artifact(1).read_bytes(), old.artifact(1).read_bytes())
        self.assertEqual(child.state()['1']['completed_at'], old.state()['1']['completed_at'])
        self.assertNotEqual(child.state()['1']['signature'], old.state()['1']['signature'])
        for key in ('observed_until', 'request_budget', 'packages', 'model_revision', 'model_dir'):
            self.assertEqual(child.config[key], old.config[key])
        self.assertEqual(child.params, dict(old.params, min_active_days=5))
        self.assertEqual(child.config['parent_experiment']['config_sha256'], common.sha(old.config_path.read_bytes()))
        self.assertEqual(child.config['method_version'], '1.5.0')
        self.assertEqual(child.cache, old.cache)
        self.assertEqual(child.config['code_sha256'], runtime.code_hash())
        self.assertTrue((self.root / 'versioni' / runtime.code_hash() / '00_prepara_esperimento.py').is_file())

    def test_repeat_old_output_reuses_existing_derived_results(self):
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        child.save(2, {'meta': {'review_gaps': []}, 'messages': []})
        before = self.snapshot(derived)
        self.assertEqual(derivation.upgrade_output(self.parent), derived)
        self.assertEqual(self.snapshot(derived), before)

    def test_complete_old_observation_needs_force_then_reuses_child(self):
        parent = self.parent_experiment()
        parent.save(2, {'meta': {}, 'messages': []})
        original = self.snapshot(self.parent)
        self.assertEqual(derivation.upgrade_output(self.parent), self.parent)
        self.assertFalse(self.parent.with_name('owner_repo_metodo15').exists())
        derived = derivation.upgrade_output(self.parent, force=True)
        self.assertTrue(runtime.Experiment(derived, read_only=True).valid(2))
        self.assertEqual(derivation.upgrade_output(self.parent), derived)
        self.assertEqual(self.snapshot(self.parent), original)

    def test_current_method_does_not_derive_even_when_forced(self):
        derived = derivation.upgrade_output(self.parent)
        before = self.snapshot(derived)
        self.assertEqual(derivation.upgrade_output(derived, force=True), derived)
        self.assertEqual(self.snapshot(derived), before)

    def test_unrelated_existing_folder_is_preserved(self):
        occupied = self.parent.with_name('owner_repo_metodo15')
        occupied.mkdir()
        (occupied / 'notes.txt').write_text('keep me')
        derived = derivation.upgrade_output(self.parent)
        self.assertNotEqual(derived, occupied)
        self.assertTrue(derived.name.startswith('owner_repo_metodo15_'))
        self.assertEqual((occupied / 'notes.txt').read_text(), 'keep me')

    def test_changed_shared_cache_or_parent_config_is_rejected(self):
        derived = derivation.upgrade_output(self.parent)
        path = derived / 'esperimento.json'
        config = common.load(path)
        config['cache_dir'] = str(self.root / 'unrelated-cache')
        common.dump(path, config)
        with self.assertRaisesRegex(ValueError, 'cache condivisa'):
            runtime.Experiment(derived, read_only=True)
        config['cache_dir'] = str(self.parent / 'cache')
        common.dump(path, config)
        old = common.load(self.parent / 'esperimento.json')
        old['request_budget'] = 123
        common.dump(self.parent / 'esperimento.json', old)
        with self.assertRaisesRegex(ValueError, 'originale.*modificata'):
            runtime.Experiment(derived, read_only=True)

    def test_invalid_commit_artifact_is_not_copied(self):
        (self.parent / '01_commit.json').write_text('changed')
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        self.assertFalse(child.artifact(1).exists())
        self.assertEqual(child.state(), {})

    def test_shared_cache_cannot_be_reused_for_different_repository_or_date(self):
        derived = derivation.upgrade_output(self.parent)
        path = derived / 'esperimento.json'
        original = common.load(path)
        for field, value in (('repository', 'other/repo'), ('observed_until', '2026-10-08T12:00:00Z')):
            with self.subTest(field=field):
                changed = dict(original, **{field: value})
                common.dump(path, changed)
                with self.assertRaisesRegex(ValueError, 'stesso repository e la stessa data'):
                    runtime.Experiment(derived, read_only=True)
        common.dump(path, original)

    def test_read_only_mode_never_creates_cache_or_changes_log(self):
        parent = self.parent_experiment()
        for file in parent.cache.iterdir():
            file.unlink()
        parent.cache.rmdir()
        sentinel = self.root / 'sentinel.log'
        common.LOG_FILE = sentinel
        before = self.snapshot(self.parent)
        self.parent_experiment()
        self.assertEqual(common.LOG_FILE, sentinel)
        self.assertFalse(parent.cache.exists())
        derived = derivation.upgrade_output(self.parent)
        self.assertEqual(self.snapshot(self.parent), before)
        self.assertNotIn('cache_dir', common.load(derived / 'esperimento.json'))

    def test_retry_missing_review_preserves_outputs_and_manual_annotations(self):
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        child.save(2, {'meta': {'review_gaps': [{'pull_number': 6357, 'status': 404}]}, 'messages': []})
        state = child.state()
        state.update({str(stage): {'stale': True} for stage in range(3, 9)})
        common.dump(child.state_path, state)
        (derived / 'annotazioni_manuali.csv').write_text('developer,result\n')
        outputs = {str(path.relative_to(derived)): path.read_bytes() for path in derived.iterdir()
                   if path.is_file() and path.name != 'stato.json'}
        self.assertTrue(derivation.retry_missing_reviews(child))
        self.assertEqual(child.state(), {'1': state['1']})
        self.assertTrue(child.valid(1))
        self.assertFalse(child.valid(2))
        self.assertEqual(outputs, {str(path.relative_to(derived)): path.read_bytes() for path in derived.iterdir()
                                   if path.is_file() and path.name != 'stato.json'})

    def test_retry_complete_review_collection_is_noop(self):
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        self.assertFalse(derivation.retry_missing_reviews(child))
        child.save(2, {'meta': {'review_gaps': []}, 'messages': []})
        before = child.state_path.read_bytes()
        self.assertFalse(derivation.retry_missing_reviews(child))
        self.assertEqual(child.state_path.read_bytes(), before)

    def complete_method12(self, quality='complete'):
        config = common.load(self.parent / 'esperimento.json')
        config['method_version'] = '1.2.0'
        config['parameters'].update(min_active_days=12, min_history_span=90, season_min_years=2)
        common.dump(self.parent / 'esperimento.json', config)
        parent = self.parent_experiment()
        parent.mark(1)
        gaps = []
        if quality == 'review_partial':
            gaps = [{'pr_number': 42, 'http_status': 404, 'unknown_reviewers': True,
                     'possible_start': '2026-01-01T00:00:00Z',
                     'possible_end': config['observed_until']}]
        meta = {'repository': config['repository'], 'observed_until': config['observed_until'],
                'complete_in_declared_scope': quality == 'complete',
                'complete_except_missing_reviews': quality != 'generic_partial',
                'review_gaps': gaps, 'review_coverage': {'known_reviews': 2},
                'other_original_field': 'preserve exactly'}
        parent.save(2, {'schema': 1, 'meta': meta, 'messages': [], 'pull_requests': []})
        parent.save(3, {'schema': 1, 'meta': meta, 'actors': {}, 'commits': [],
                        'messages': [], 'pull_requests': []})
        parent.save(4, {'schema': 1, 'old_timing': True})
        parent.save(5, {'schema': 1, 'dataset_sha256': common.fingerprint(parent.read(3)),
                        'model': {'model_id': config['model_id'], 'model_revision': config['model_revision']},
                        'messages': []})
        parent.save(6, {'schema': 1, 'old_interactions': True})
        parent.save(7, {'schema': 1, 'old_classification': True})
        parent.artifact(8).write_text('previous report')
        parent.mark(8)
        return parent

    def test_complete_method12_reuses_only_unchanged_stages_offline(self):
        parent = self.complete_method12()
        original = self.snapshot(self.parent)
        self.assertEqual(derivation.upgrade_output(self.parent), self.parent)
        derived = derivation.upgrade_output(self.parent, force=True)
        child = runtime.Experiment(derived, read_only=True)
        self.assertEqual(child.config['method_version'], '1.5.0')
        self.assertEqual(child.params, dict(parent.params, min_active_days=5))
        self.assertEqual(child.config['derivation_policy']['reused_stages'], [1, 2, 3, 5])
        for stage in (1, 2, 3, 5):
            self.assertTrue(child.valid(stage), stage)
            self.assertEqual(child.artifact(stage).read_bytes(), parent.artifact(stage).read_bytes())
            self.assertEqual(child.state()[str(stage)]['completed_at'], parent.state()[str(stage)]['completed_at'])
        for stage in (4, 6, 7, 8):
            self.assertFalse(child.valid(stage), stage)
            self.assertFalse(child.artifact(stage).exists())
        self.assertEqual(original, self.snapshot(self.parent))

    def test_partial_dataset_metadata_is_preserved_without_promotion(self):
        for quality in ('review_partial', 'generic_partial'):
            with self.subTest(quality=quality):
                parent = self.complete_method12(quality)
                derived = derivation.upgrade_output(self.parent, force=True)
                child = runtime.Experiment(derived, read_only=True)
                self.assertTrue(child.valid(3))
                self.assertTrue(child.valid(5))
                self.assertEqual(child.read(3), parent.read(3))
                self.assertFalse(child.read(3)['meta']['complete_in_declared_scope'])
                self.assertEqual(child.read(3)['meta']['complete_except_missing_reviews'],
                                 quality == 'review_partial')

    def test_legacy_dataset_without_review_contract_is_regenerated(self):
        parent = self.complete_method12()
        value = parent.read(3)
        value['meta'].pop('complete_except_missing_reviews')
        parent.save(3, value)
        derived = derivation.upgrade_output(self.parent, force=True)
        child = runtime.Experiment(derived, read_only=True)
        self.assertTrue(child.valid(2))
        self.assertFalse(child.artifact(3).exists())
        self.assertFalse(child.artifact(5).exists())

    def test_invalid_review_gap_contract_is_not_copied(self):
        parent = self.complete_method12('review_partial')
        value = parent.read(3)
        value['meta']['review_gaps'][0]['http_status'] = 403
        parent.save(3, value)
        derived = derivation.upgrade_output(self.parent, force=True)
        child = runtime.Experiment(derived, read_only=True)
        self.assertTrue(child.valid(2))
        self.assertFalse(child.artifact(3).exists())

    def test_sentiment_reuse_requires_dataset_and_frozen_model_match(self):
        for field, value in (('dataset_sha256', 'unrelated dataset'), ('model_id', 'unrelated/model')):
            with self.subTest(field=field):
                parent = self.complete_method12()
                scored = parent.read(5)
                if field == 'dataset_sha256':
                    scored[field] = value
                else:
                    scored['model'][field] = value
                parent.save(5, scored)
                derived = derivation.upgrade_output(self.parent, force=True)
                child = runtime.Experiment(derived, read_only=True)
                self.assertTrue(child.valid(3))
                self.assertFalse(child.artifact(5).exists())

    def test_explicit_profile_overrides_old_custom_threshold_only(self):
        config = common.load(self.parent / 'esperimento.json')
        config['parameters'].update(min_active_days=30, min_history_span=120)
        common.dump(self.parent / 'esperimento.json', config)
        self.parent_experiment().mark(1)
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        self.assertEqual(child.params, dict(config['parameters'], min_active_days=5))
        self.assertEqual(child.config['derivation_policy']['parameter_changes']['min_active_days'],
                         {'previous': 30, 'current': 5})
        current = common.load(child.config_path)
        current['parameters']['min_active_days'] = 9
        common.dump(child.config_path, current)
        before = child.config_path.read_bytes()
        self.assertEqual(derivation.upgrade_output(derived, force=True), derived)
        self.assertEqual(child.config_path.read_bytes(), before)

    def test_manual_review_is_kept_as_historical_backup(self):
        manual = self.parent / 'revisione_manuale.csv'
        manual.write_text('developer,label\ndeveloper,human annotation\n')
        original = self.snapshot(self.parent)
        derived = derivation.upgrade_output(self.parent)
        child = runtime.Experiment(derived, read_only=True)
        backup = derived / 'revisione_manuale_precedente.csv'
        self.assertEqual(backup.read_bytes(), manual.read_bytes())
        self.assertFalse((derived / 'revisione_manuale.csv').exists())
        self.assertEqual(child.config['previous_manual_review']['sha256'], common.sha(manual.read_bytes()))
        self.assertEqual(original, self.snapshot(self.parent))

    def test_matching_child_must_use_the_requested_permissive_profile(self):
        derived = derivation.upgrade_output(self.parent)
        config = common.load(derived / 'esperimento.json')
        config['parameters']['min_active_days'] = 12
        common.dump(derived / 'esperimento.json', config)
        selected = derivation.upgrade_output(self.parent)
        self.assertNotEqual(selected, derived)
        self.assertEqual(common.load(selected / 'esperimento.json')['parameters']['min_active_days'], 5)

    def test_parent_data_update_does_not_reuse_stale_child(self):
        parent = self.complete_method12('review_partial')
        previous = derivation.upgrade_output(self.parent, force=True)
        before = self.snapshot(previous)
        data = parent.read(2)
        data['meta']['review_gaps'] = []
        data['meta']['complete_in_declared_scope'] = True
        parent.save(2, data)
        updated = derivation.upgrade_output(self.parent, force=True)
        self.assertNotEqual(previous, updated)
        current = runtime.Experiment(updated, read_only=True)
        self.assertTrue(current.valid(2))
        self.assertEqual(current.read(2), data)
        self.assertFalse(current.artifact(3).exists())
        self.assertEqual(before, self.snapshot(previous))

    def inherited_method12(self):
        owner = self.complete_method12('review_partial')
        inputs = {stage: owner.read(stage) for stage in (1, 2, 3, 5)}
        config = common.load(owner.config_path)
        config['method_version'] = '1.1.0'
        common.dump(owner.config_path, config)
        owner.mark(1)
        intermediate = self.parent.with_name(self.parent.name + '_metodo12')
        config = dict(config, method_version='1.2.0', code_sha256=runtime.freeze_sources(),
                      parent_experiment={'path': str(owner.path),
                                         'config_sha256': common.sha(owner.config_path.read_bytes()),
                                         'code_sha256': owner.config['code_sha256']},
                      cache_dir=str(owner.cache))
        # Formato 1.2 originale: il proprietario fisico era il padre diretto.
        common.dump(intermediate / 'esperimento.json', config)
        scientific = runtime.Experiment(intermediate, read_only=True)
        for stage in (1, 2, 3, 5):
            scientific.save(stage, inputs[stage])
        return owner, scientific

    def test_method12_inherited_cache_keeps_physical_and_scientific_provenance(self):
        owner, scientific = self.inherited_method12()
        owner_before, scientific_before = self.snapshot(owner.path), self.snapshot(scientific.path)
        derived = derivation.upgrade_output(scientific.path, force=True)
        child = runtime.Experiment(derived, read_only=True)
        self.assertEqual(child.path.name, 'owner_repo_metodo12_metodo15')
        self.assertEqual(child.cache, owner.cache)
        self.assertEqual(child.config['parent_experiment']['path'], str(scientific.path))
        self.assertEqual(child.config['cache_owner_experiment']['path'], str(owner.path))
        self.assertEqual(child.config['cache_owner_experiment'], scientific.cache_owner)
        for stage in (1, 2, 3, 5):
            self.assertTrue(child.valid(stage), stage)
        self.assertEqual(owner_before, self.snapshot(owner.path))
        self.assertEqual(scientific_before, self.snapshot(scientific.path))

    def test_inherited_cache_rejects_unrelated_owner_or_changed_ancestor(self):
        owner, scientific = self.inherited_method12()
        derived = derivation.upgrade_output(scientific.path, force=True)
        config_path = derived / 'esperimento.json'
        original = common.load(config_path)
        changed = common.load(config_path)
        changed['cache_owner_experiment']['path'] = str(scientific.path)
        common.dump(config_path, changed)
        with self.assertRaisesRegex(ValueError, 'proprietario'):
            runtime.Experiment(derived, read_only=True)
        common.dump(config_path, original)
        ancestor = common.load(owner.config_path)
        ancestor['request_budget'] += 1
        common.dump(owner.config_path, ancestor)
        with self.assertRaisesRegex(ValueError, 'originale.*modificata'):
            runtime.Experiment(derived, read_only=True)

    def test_inherited_cache_rejects_different_repository_or_cutoff(self):
        owner, scientific = self.inherited_method12()
        derived = derivation.upgrade_output(scientific.path, force=True)
        path = derived / 'esperimento.json'
        config = common.load(path)
        for field, value in (('repository', 'unrelated/repo'), ('observed_until', '2026-10-08T12:00:00Z')):
            with self.subTest(field=field):
                common.dump(path, dict(config, **{field: value}))
                with self.assertRaisesRegex(ValueError, 'stesso repository e la stessa data'):
                    runtime.Experiment(derived, read_only=True)
        common.dump(path, config)

    def complete_method13(self, active_days=5):
        parent = self.complete_method12('review_partial')
        inputs = {stage: parent.read(stage) for stage in (1, 2, 3, 5)}
        config = common.load(parent.config_path)
        config['method_version'] = '1.3.0'
        config['parameters']['min_active_days'] = active_days
        common.dump(parent.config_path, config)
        parent = self.parent_experiment()
        parent.mark(1)
        parent.save(2, inputs[2])
        parent.save(3, inputs[3])
        parent.save(4, {'schema': 1, 'dataset_sha256': common.fingerprint(inputs[3]),
                        'observed_until': config['observed_until'],
                        'parameters': config['parameters'], 'authors': {}})
        parent.save(5, inputs[5])
        return parent

    def test_method13_reuses_all_five_unchanged_stages_and_preserves_custom_profile(self):
        parent = self.complete_method13(active_days=12)
        before = self.snapshot(parent.path)
        derived = derivation.upgrade_output(parent.path, force=True)
        child = runtime.Experiment(derived, read_only=True)
        self.assertEqual(child.params, parent.params)
        self.assertEqual(child.config['derivation_policy']['parameter_changes'], {})
        self.assertEqual(child.config['derivation_policy']['reused_stages'], [1, 2, 3, 4, 5])
        for stage in range(1, 6):
            self.assertTrue(child.valid(stage))
            self.assertEqual(child.artifact(stage).read_bytes(), parent.artifact(stage).read_bytes())
            self.assertEqual(child.state()[str(stage)]['completed_at'], parent.state()[str(stage)]['completed_at'])
        for stage in (6, 7, 8):
            self.assertFalse(child.valid(stage))
        self.assertEqual(before, self.snapshot(parent.path))

    def test_method14_to15_reuses_sentiment_across_cpu_cuda_build_only(self):
        parent = self.complete_method13()
        config = common.load(parent.config_path)
        inputs = {stage: parent.read(stage) for stage in range(1, 6)}
        config.update(method_version='1.4.0', packages={'torch': '2.8.0+cpu'})
        common.dump(parent.config_path, config)
        with patch.object(runtime, 'package_versions', return_value=config['packages']):
            parent = self.parent_experiment()
            for stage in range(1, 6):
                parent.save(stage, inputs[stage])
        before = self.snapshot(parent.path)
        installed = {'torch': '2.8.0+cu126'}
        with patch.object(runtime, 'package_versions', return_value=installed), patch.object(derivation, 'package_versions', return_value=installed):
            child_path = derivation.upgrade_output(parent.path, force=True)
            child = runtime.Experiment(child_path, read_only=True)
            self.assertEqual(child.config['method_version'], '1.5.0')
            self.assertEqual(child.config['packages'], installed)
            self.assertEqual(child.config['derivation_policy']['reused_stages'], [1, 2, 3, 4, 5])
            self.assertTrue(child.valid(5))
            self.assertEqual(child.artifact(5).read_bytes(), parent.artifact(5).read_bytes())
            self.assertFalse(child.valid(6))
        self.assertEqual(before, self.snapshot(parent.path))

    def test_temporal_reuse_requires_same_parameters_and_dataset(self):
        for field in ('parameters', 'dataset_sha256'):
            with self.subTest(field=field):
                parent = self.complete_method13()
                temporal = parent.read(4)
                temporal[field] = {'different': 1} if field == 'parameters' else 'another dataset'
                parent.save(4, temporal)
                derived = derivation.upgrade_output(parent.path, force=True)
                child = runtime.Experiment(derived, read_only=True)
                self.assertTrue(child.valid(3))
                self.assertTrue(child.valid(5))
                self.assertFalse(child.artifact(4).exists())

    def test_matching_child_changes_when_source_temporal_artifact_changes(self):
        parent = self.complete_method13()
        first = derivation.upgrade_output(parent.path, force=True)
        before = self.snapshot(first)
        temporal = parent.read(4)
        temporal['annotation'] = 'updated feature output'
        parent.save(4, temporal)
        second = derivation.upgrade_output(parent.path, force=True)
        self.assertNotEqual(first, second)
        self.assertEqual(before, self.snapshot(first))
        self.assertEqual(runtime.Experiment(second, read_only=True).read(4), temporal)


if __name__ == '__main__':
    unittest.main()

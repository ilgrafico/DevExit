"""Scelta CPU/GPU, provenienza dei punteggi e ripresa verificabile dello studio."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ragequit import common, execution, runtime
from ragequit.pretrained_sentiment import (PretrainedSentiment, SENTIMENT_PACKAGES,
                                          compatible_versions, execution_options, select_device)
import test_pretrained as pretrained_tests


class DeviceTests(unittest.TestCase):
    def test_explicit_cpu_does_not_probe_or_require_cuda(self):
        torch = Mock()
        torch.device.side_effect = lambda value: value
        self.assertEqual(select_device(torch, 'cpu'), 'cpu')
        torch.cuda.is_available.assert_not_called()

    def test_auto_selects_cuda_if_available_and_otherwise_cpu(self):
        torch = Mock()
        torch.device.side_effect = lambda value: value
        for available, expected in ((True, 'cuda:0'), (False, 'cpu')):
            torch.cuda.is_available.return_value = available
            self.assertEqual(select_device(torch, 'auto'), expected)

    def test_explicit_gpu_fails_clearly_without_silent_cpu_fallback(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, '--device cpu'):
            select_device(torch, 'gpu')

    def test_options_and_batch_size_are_validated(self):
        for value in (0, -1, True, 1.5, 257):
            with self.assertRaises(ValueError):
                execution_options('cpu', value)
        with self.assertRaises(ValueError):
            execution_options('unknown')
        self.assertEqual(execution_options('gpu', 8), {'device': 'gpu', 'batch_size': 8})

    def test_only_cpu_cuda_build_change_of_same_torch_release_is_compatible(self):
        a = {'torch': '2.8.0+cpu', 'transformers': '4.57.1'}
        self.assertTrue(compatible_versions(a, dict(a, torch='2.8.0+cu126')))
        for b in (dict(a, torch='2.9.0+cu126'), dict(a, transformers='4.58.0'),
                  dict(a, torch='2.8.0+unverified'), {'torch': '2.8.0+cpu'}):
            self.assertFalse(compatible_versions(a, b))


class ExecutionDerivationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'ragequit').mkdir()
        (self.root / '00_prepara_esperimento.py').write_text('old setup')
        self.rules = self.root / 'ragequit' / 'rules.py'
        self.rules.write_text('old rules')
        self.old_packages = {name: '1' for name in SENTIMENT_PACKAGES}
        self.old_packages['torch'] = '2.8.0+cpu'
        self.installed = dict(self.old_packages)
        self.enterContext(patch.object(runtime, 'ROOT', self.root))
        self.enterContext(patch.object(runtime, 'package_versions', side_effect=lambda: self.installed.copy()))
        self.enterContext(patch.object(execution, 'package_versions', side_effect=lambda: self.installed.copy()))
        self.enterContext(patch.object(runtime, 'log'))
        self.enterContext(patch.object(execution, 'log'))
        self.addCleanup(setattr, common, 'LOG_FILE', common.LOG_FILE)
        original = runtime.freeze_sources()
        self.parent = self.root / 'esperimenti' / 'owner_repo'
        common.dump(self.parent / 'esperimento.json', {
            'schema': 1, 'repository': 'owner/repo', 'observed_until': '2026-10-08T12:00:00Z',
            'created_at': '2026-10-08T12:00:00Z', 'parameters': {'min_active_days': 5},
            'code_sha256': original, 'packages': self.old_packages, 'method_version': '1.5.0',
            'model_id': 'model', 'model_revision': 'revision', 'model_dir': str(self.root / 'model')})
        parent = runtime.Experiment(self.parent)
        for stage in range(1, 5):
            parent.save(stage, {'stage': stage})
        (parent.cache / 'cpu-cache-example.json').write_text('saved original data')
        (self.parent / 'revisione_manuale.csv').write_text('human annotation')
        self.rules.write_text('new execution code, same scientific rules')
        self.installed['torch'] = '2.8.0+cu126'

    def snapshot(self, directory):
        return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob('*') if p.is_file()}

    def test_gpu_derivation_keeps_inputs_cutoff_parameters_cache_and_original(self):
        before = self.snapshot(self.parent)
        child_path = execution.prepare_execution(self.parent, 'gpu', 16)
        child = runtime.Experiment(child_path, read_only=True)
        old = runtime.Experiment(self.parent, source_root=runtime.sources_for_experiment(self.parent),
                                 read_only=True, verify_packages=False)
        self.assertEqual(self.snapshot(self.parent), before)
        self.assertEqual(child.params, old.params)
        self.assertEqual(child.config['observed_until'], old.config['observed_until'])
        self.assertEqual(child.cache, old.cache)
        self.assertEqual(child.config['packages']['torch'], '2.8.0+cu126')
        self.assertEqual(child.config['legacy_sentiment_versions'], [self.old_packages])
        for stage in range(1, 5):
            self.assertTrue(child.valid(stage))
            self.assertEqual(child.artifact(stage).read_bytes(), old.artifact(stage).read_bytes())
            self.assertEqual(child.state()[str(stage)]['completed_at'], old.state()[str(stage)]['completed_at'])
        self.assertFalse(child.valid(5))
        self.assertEqual((child_path / 'revisione_manuale_precedente.csv').read_text(), 'human annotation')

    def test_repeat_command_reuses_child_and_new_settings_make_separate_child(self):
        first = execution.prepare_execution(self.parent, 'gpu', 16)
        self.assertEqual(execution.prepare_execution(self.parent, 'gpu', 16), first)
        second = execution.prepare_execution(self.parent, 'cpu', 4)
        self.assertNotEqual(first, second)
        self.assertEqual(runtime.Experiment(second, read_only=True).config['sentiment_execution']['device'], 'cpu')
        self.assertEqual(execution.prepare_execution(first, 'gpu', 16), first)

    def test_modified_input_is_never_promoted_and_changes_derivation_identity(self):
        first = execution.prepare_execution(self.parent, 'gpu')
        (self.parent / '04_tempi.json').write_text('tampered')
        second = execution.prepare_execution(self.parent, 'gpu')
        self.assertNotEqual(first, second)
        self.assertFalse(runtime.Experiment(second, read_only=True).valid(4))

    def test_other_dependency_change_is_rejected_without_creating_child(self):
        self.installed['transformers'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Dipendenze incompatibili'):
            execution.prepare_execution(self.parent, 'gpu')
        self.assertEqual(len(list(self.parent.parent.iterdir())), 1)

    def test_reading_historical_packages_cannot_enable_writes(self):
        with self.assertRaisesRegex(ValueError, 'soltanto per leggere'):
            runtime.Experiment(self.parent, source_root=runtime.sources_for_experiment(self.parent), verify_packages=False)
        historical = runtime.Experiment(self.parent, source_root=runtime.sources_for_experiment(self.parent),
                                        read_only=True, verify_packages=False)
        with self.assertRaisesRegex(ValueError, 'sola lettura'):
            historical.save(1, {'tampered': True})
        with self.assertRaisesRegex(ValueError, 'sola lettura'):
            historical.mark(1)

    def test_no_explicit_change_preserves_old_execution_if_packages_match(self):
        self.installed = dict(self.old_packages)
        self.assertEqual(execution.prepare_execution(self.parent), self.parent)


class CacheProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pretrained_tests.TinyRobertaTests.setUpClass()

    def setUp(self):
        fixture = pretrained_tests.TinyRobertaTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.scorer = fixture.scorer

    def test_legacy_cpu_score_is_reused_without_forward_and_keeps_source(self):
        scorer = self.scorer
        text = 'This CPU score has already been computed before interruption'
        legacy = scorer.cache / 'legacy'
        key = scorer._cache_key(text)
        original = {'schema': 1, 'text_sha256': key, 'result': {
            'sentiment_status': 'ok', 'label': 'negative', 'p_negative': .7, 'p_neutral': .2, 'p_positive': .1}}
        common.dump(legacy / (key + '.json'), original)
        source = {'device': 'cpu', 'versions': {'torch': '2.8.0+cpu'}, 'legacy_cpu_cache': True}
        scorer.cache_sources.append((legacy, 'original-cpu', source, True))
        with patch.object(scorer.model, 'forward', side_effect=AssertionError('Do not repeat inference')):
            result = scorer.score(text)
        self.assertEqual(result['sentiment_source'], 'original-cpu')
        self.assertEqual(result['p_negative'], .7)
        self.assertEqual(scorer.meta['new_forward_texts'], 0)
        self.assertEqual(scorer.meta['source_message_counts'], {'original-cpu': 1})
        self.assertEqual(common.load(legacy / (key + '.json')), original)

    def test_mismatched_provenance_in_cache_is_rejected(self):
        scorer = self.scorer
        text = 'This result must retain its verified execution provenance'
        scorer.score(text)
        path = scorer.cache / (scorer._cache_key(text) + '.json')
        saved = common.load(path)
        saved['source'] = 'different-source'
        common.dump(path, saved)
        scorer.memo.clear()
        with self.assertRaisesRegex(ValueError, 'Cache di sentiment incompatibile'):
            scorer.score(text)

    def test_constructor_finds_compatible_manifest_cache_from_different_batch(self):
        text = 'A result computed in another batch must remain attributable'
        with tempfile.TemporaryDirectory() as directory, \
             patch('ragequit.pretrained_sentiment.prepare_checkpoint', return_value=(Path(directory), {'fixture': 1})), \
             patch('transformers.AutoTokenizer.from_pretrained', return_value=pretrained_tests.FakeTokenizer()), \
             patch('transformers.AutoModelForSequenceClassification.from_pretrained', return_value=self.scorer.model), \
             patch('langid.langid.LanguageIdentifier.from_modelstring', return_value=pretrained_tests.FakeLanguage()):
            first = PretrainedSentiment(directory, directory, device='cpu', batch_size=4)
            result = first.score(text)
            second = PretrainedSentiment(directory, directory, device='cpu', batch_size=8)
            with patch.object(second.model, 'forward', side_effect=AssertionError('Reuse manifest cache')):
                reused = second.score(text)
            self.assertEqual(reused, result)
            self.assertNotEqual(first.cache_identity, second.cache_identity)
            self.assertEqual(reused['sentiment_source'], first.cache_identity)
            self.assertEqual(second.meta['cache_hits'], 1)

    def test_new_results_and_cached_results_keep_identical_source(self):
        scorer = self.scorer
        text = 'The GPU execution source must be preserved in saved results'
        first = scorer.score(text)
        scorer.memo.clear()
        second = scorer.score(text)
        self.assertEqual(first, second)
        self.assertEqual(scorer.meta['new_forward_texts'], 1)
        self.assertEqual(scorer.meta['cache_hits'], 1)

    def test_out_of_memory_explains_smaller_batch_and_keeps_previous_cache(self):
        scorer = self.scorer
        text = 'This result was saved before the GPU ran out of memory'
        saved = scorer.score(text)
        with patch.object(scorer.model, 'forward', side_effect=scorer.torch.cuda.OutOfMemoryError('fixture')):
            with self.assertRaisesRegex(RuntimeError, '--batch-size 2'):
                scorer.score('Another uncached text that exceeds available GPU memory now')
            scorer.memo.clear()
            self.assertEqual(scorer.score(text), saved)


class LauncherDeviceTests(unittest.TestCase):
    def test_report_discloses_mixed_cpu_gpu_sources(self):
        from ragequit.reporting import render_report
        meta = {'device': 'cuda:0', 'device_name': 'Example GPU', 'batch_size': 16,
                'inference_sources': {'old': {'device': 'cpu'}, 'new': {'device': 'cuda:0'}}}
        with tempfile.TemporaryDirectory() as directory:
            report = render_report(directory, {'meta': {}}, [], [], meta, {})
            html = report.read_text(encoding='utf-8')
        self.assertIn('Example GPU', html)
        self.assertIn('lotti da 16 testi', html)
        self.assertIn('più dispositivi: cpu, cuda:0', html)
        self.assertIn('Piccole differenze numeriche', html)

    def test_requested_device_derives_existing_study_before_invoking_frozen_code(self):
        spec = importlib.util.spec_from_file_location('device_launcher', ROOT / 'avvia_analisi.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        experiment = Mock()
        experiment.valid.return_value = True
        experiment.config = {'observed_until': '2026-10-08T12:00:00Z'}
        with patch.object(launcher, 'select_output', return_value=Path('original')), \
             patch.object(launcher, 'select_device', return_value='cuda:0'), \
             patch.object(launcher, 'prepare_execution', return_value=Path('derived')) as derive, \
             patch.object(launcher, 'upgrade_output', return_value=Path('derived')), \
             patch.object(launcher, 'sources_for_experiment', return_value=ROOT), \
             patch.object(launcher, 'Experiment', return_value=experiment), \
             patch.object(launcher, 'invoke', return_value=0) as invoke, patch.object(launcher, 'log'):
            self.assertEqual(launcher.main(['owner/repo', '--device', 'gpu', '--batch-size', '8', '--no-open']), 0)
            derive.assert_called_once_with(Path('original'), 'gpu', 8)
            self.assertIn('--device', invoke.call_args_list[0].args[1])
            self.assertTrue(all('derived' in call.args[1] for call in invoke.call_args_list))


if __name__ == '__main__':
    unittest.main()

"""Avvio interattivo, credenziali nascoste e ripresa con il codice originale."""
import argparse
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('thesis_launcher', ROOT / 'avvia_analisi.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
from ragequit import common, runtime


class InputTests(unittest.TestCase):
    def test_repository_normalization_without_accepting_other_hosts(self):
        for text in [' https://github.com/NetworkX/networkx/ ', '"https://github.com/NetworkX/networkx.git"',
                     'https://github.com/NetworkX/networkx?tab=readme#readme', 'NetworkX/networkx']:
            self.assertEqual(common.repo_name(text), 'NetworkX/networkx')
        for text in ['', 'https://github.com.evil.test/a/b', 'https://token@github.com/a/b',
                     'https://github.com/a/b/tree/main', 'a/../../b']:
            with self.assertRaises(ValueError):
                common.repo_name(text)

    def test_invalid_repository_reprompts_before_running_anything(self):
        with patch.object(sys.stdin, 'isatty', return_value=True), patch('builtins.input', side_effect=['', 'wrong', 'owner/repo']), patch.object(launcher,'log'):
            self.assertEqual(launcher.ask_repository(), 'owner/repo')

    def test_noninteractive_missing_repository_explains_argument(self):
        with patch.object(sys.stdin, 'isatty', return_value=False), patch.object(launcher,'invoke') as invoke, patch.object(launcher,'log') as log:
            self.assertEqual(launcher.main([]), 2)
            invoke.assert_not_called()
            self.assertIn('terminale interattivo', log.call_args.args[0])

    def test_eof_and_interrupt_are_clean_cancellation(self):
        for error in (EOFError, KeyboardInterrupt):
            with patch.object(sys.stdin,'isatty',return_value=True),patch('builtins.input',side_effect=error),patch.object(launcher,'invoke') as invoke,patch.object(launcher,'log'):
                self.assertEqual(launcher.main([]),130)
                invoke.assert_not_called()

    def test_empty_token_reuses_existing_without_echo(self):
        with patch.dict(os.environ, {'GITHUB_TOKEN':'test_existing_secret'},clear=True), patch.object(sys.stdin,'isatty',return_value=True),patch.object(runtime.getpass,'getpass',return_value='') as getpass:
            runtime.ensure_token(interactive=True)
            self.assertEqual(os.environ['GITHUB_TOKEN'],'test_existing_secret')
            self.assertNotIn('test_existing_secret',getpass.call_args.args[0])

    def test_invalid_token_retry_never_logs_the_value(self):
        with patch.dict(os.environ,{},clear=True),patch.object(sys.stdin,'isatty',return_value=True),patch.object(runtime.getpass,'getpass',side_effect=['',"'bad_secret'",'test_new_secret']),patch.object(runtime,'log') as log:
            runtime.ensure_token(interactive=True)
            self.assertEqual(os.environ['GITHUB_TOKEN'],'test_new_secret')
            self.assertNotIn('bad_secret',str(log.call_args_list))
            self.assertNotIn('test_new_secret',str(log.call_args_list))

    def test_explicit_token_env_does_not_prompt_in_cli_mode(self):
        with patch.dict(os.environ,{'GITHUB_TOKEN':'test_env_secret'},clear=True),patch.object(runtime.getpass,'getpass') as getpass:
            runtime.ensure_token()
            getpass.assert_not_called()


class OutputSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.patch=patch.object(launcher,'ROOT',self.root)
        self.patch.start();self.addCleanup(self.patch.stop)

    def saved(self,name,date='2026-10-07T12:00:00Z'):
        path=self.root/'esperimenti'/name
        common.dump(path/'esperimento.json',{'repository':'owner/repo','created_at':date,'observed_until':date})
        return path

    def test_default_finds_latest_matching_observation(self):
        self.saved('old','2026-10-01T12:00:00Z')
        newest=self.saved('new')
        common.dump(self.root/'esperimenti'/'different'/'esperimento.json',{'repository':'other/repo','created_at':'2030'})
        self.assertEqual(launcher.default_output('OWNER/REPO'),newest)

    def test_resume_preserves_directory_and_config(self):
        path=self.saved('old');before=(path/'esperimento.json').read_bytes()
        with patch('builtins.input',return_value=''),patch.object(launcher,'log'):
            result=launcher.select_output('owner/repo',argparse.Namespace(output=None,nuovo=False),True)
        self.assertEqual(result,path)
        self.assertEqual((path/'esperimento.json').read_bytes(),before)

    def test_new_observation_never_reuses_nonempty_folder(self):
        old=self.saved('old')
        with patch('builtins.input',side_effect=['invalid','2']),patch.object(launcher,'log'):
            new=launcher.select_output('owner/repo',argparse.Namespace(output=None,nuovo=False),True)
        self.assertNotEqual(old,new);self.assertFalse(new.exists())
        with self.assertRaises(ValueError):
            launcher.select_output('owner/repo',argparse.Namespace(output=str(old),nuovo=True),False)


class FrozenCodeTests(unittest.TestCase):
    def test_exact_original_version_is_selected_after_update(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'ragequit').mkdir()
            (root/'00_prepara_esperimento.py').write_text('old setup\n')
            (root/'avvia_analisi.py').write_text('old launcher\n')
            (root/'ragequit'/'rules.py').write_text('old rules\n')
            with patch.object(runtime,'ROOT',root):
                original=runtime.freeze_sources()
                experiment=root/'esperimenti'/'repo'
                common.dump(experiment/'esperimento.json',{'code_sha256':original})
                self.assertEqual(runtime.sources_for_experiment(experiment),root)
                (root/'avvia_analisi.py').write_text('new interactive launcher\n')
                frozen=runtime.sources_for_experiment(experiment)
                self.assertEqual(runtime.code_hash(frozen),original)
                self.assertEqual((frozen/'avvia_analisi.py').read_text(),'old launcher\n')
                (frozen/'ragequit'/'rules.py').write_text('tampered\n')
                with self.assertRaises(ValueError):runtime.sources_for_experiment(experiment)

    def test_untrusted_snapshot_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            common.dump(Path(directory)/'esperimento.json',{'code_sha256':'../../other'})
            with self.assertRaises(ValueError):runtime.sources_for_experiment(directory)


class LauncherFlowTests(unittest.TestCase):
    def test_method_upgrade_dispatches_derived_folder(self):
        original=Path('saved');derived=Path('saved_metodo14')
        experiment=Mock();experiment.config={'observed_until':'2026-10-01T00:00:00Z'};experiment.valid.return_value=True
        with patch.object(launcher,'select_output',return_value=original),patch.object(launcher,'upgrade_output',return_value=derived) as upgrade,patch.object(launcher,'sources_for_experiment',return_value=ROOT),patch.object(launcher,'invoke',return_value=0) as invoke,patch.object(launcher,'Experiment',return_value=experiment),patch.object(launcher,'ensure_token'),patch.object(launcher,'log'):
            self.assertEqual(launcher.main(['owner/repo','--aggiorna-metodo','--no-open']),0)
            upgrade.assert_called_once_with(original,force=True)
            self.assertIn(str(derived),invoke.call_args_list[0].args[1])
            self.assertTrue(all(call.args[1]==['--esperimento',str(derived)] for call in invoke.call_args_list[1:]))

    def test_explicit_retry_is_applied_before_token_and_pipeline(self):
        experiment=Mock();experiment.config={'observed_until':'2026-10-01T00:00:00Z'};experiment.valid.return_value=False
        with patch.object(launcher,'select_output',return_value=Path('saved')),patch.object(launcher,'upgrade_output',return_value=Path('saved')),patch.object(launcher,'sources_for_experiment',return_value=ROOT),patch.object(launcher,'invoke',return_value=0),patch.object(launcher,'Experiment',return_value=experiment),patch.object(launcher,'retry_missing_reviews') as retry,patch.object(launcher,'ensure_token') as token,patch.object(launcher,'log'):
            self.assertEqual(launcher.main(['owner/repo','--ritenta-review-mancanti','--no-open']),0)
            retry.assert_called_once_with(experiment)
            token.assert_called_once_with(False,interactive=False)

    def test_guided_run_propagates_repo_token_and_frozen_sources(self):
        experiment=Mock();experiment.config={'observed_until':'2026-10-01T00:00:00Z'};experiment.valid.return_value=False
        frozen=Path('frozen');output=Path('saved')
        with patch.object(launcher,'ask_repository',return_value='owner/repo'),patch.object(launcher,'select_output',return_value=output),patch.object(launcher,'sources_for_experiment',return_value=frozen),patch.object(launcher,'invoke',return_value=0) as invoke,patch.object(launcher,'Experiment',return_value=experiment),patch.object(launcher,'ensure_token') as token,patch.object(launcher,'log'):
            self.assertEqual(launcher.main(['--no-open']),0)
            token.assert_called_once_with(False,interactive=True)
            self.assertEqual(invoke.call_count,9)
            self.assertEqual(invoke.call_args_list[0].args[1][0],'owner/repo')
            self.assertTrue(all(call.args[2]==frozen for call in invoke.call_args_list))

    def test_completed_report_does_not_ask_for_token_or_collect(self):
        experiment=Mock();experiment.config={'observed_until':'2026-10-01T00:00:00Z'};experiment.valid.return_value=True
        with patch.object(launcher,'default_output',return_value=Path('saved')),patch.object(launcher,'sources_for_experiment',return_value=ROOT),patch.object(launcher,'invoke',return_value=0),patch.object(launcher,'Experiment',return_value=experiment),patch.object(launcher,'ensure_token') as token,patch.object(launcher,'log'):
            self.assertEqual(launcher.main(['owner/repo','--no-open']),0)
            token.assert_not_called()

    def test_failure_stops_pipeline_at_failed_stage(self):
        experiment=Mock();experiment.config={'observed_until':'2026-10-01T00:00:00Z'};experiment.valid.return_value=False
        with patch.object(launcher,'default_output',return_value=Path('saved')),patch.object(launcher,'sources_for_experiment',return_value=ROOT),patch.object(launcher,'invoke',side_effect=[0,0,2]) as invoke,patch.object(launcher,'Experiment',return_value=experiment),patch.object(launcher,'ensure_token'),patch.object(launcher,'log'):
            self.assertEqual(launcher.main(['owner/repo','--no-open']),2)
            self.assertEqual(invoke.call_count,3)


if __name__=='__main__':unittest.main()

"""Passaggio 00: verifica ambiente e congela repository, data, parametri e codice.

Non contatta GitHub. I successivi passaggi useranno esperimento.json.
"""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys

from ragequit.common import UTC, cutoff, dump, iso, load, repo_name, log
from ragequit.configuration import parameters
from ragequit.runtime import ROOT, Experiment, freeze_sources, package_versions
from ragequit.pretrained_sentiment import execution_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', help='URL GitHub oppure proprietario/repository')
    parser.add_argument('--output', required=True, help='Nuova cartella, oppure esperimento da riprendere')
    parser.add_argument('--as-of', help='Data UTC YYYY-MM-DD o timestamp con fuso')
    parser.add_argument('--config', help='JSON con i parametri da cambiare rispetto ai default')
    parser.add_argument('--request-budget', type=int, default=4500)
    parser.add_argument('--model-dir', help='Cartella condivisa del modello CodeBERT verificato')
    parser.add_argument('--device', choices=('cpu', 'gpu', 'auto'))
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()
    try:
        options = execution_options(args.device or 'cpu', args.batch_size)
        if sys.version_info < (3, 11):
            raise ValueError('È richiesto Python 3.11 o successivo.')
        if not shutil.which('git'):
            raise ValueError('Git non trovato. Installa Git for Windows e riapri PowerShell.')
        repo = repo_name(args.repository)
        target = Path(args.output).resolve()
        if (target / 'esperimento.json').exists():
            old = Experiment(target)
            if old.config['repository'].casefold() != repo.casefold():
                raise ValueError('Questa cartella contiene un altro repository.')
            if args.as_of and iso(cutoff(args.as_of)) != old.config['observed_until']:
                raise ValueError('La data è diversa dall’esperimento salvato: scegli una nuova cartella.')
            if args.config and parameters(load(args.config)) != old.params:
                raise ValueError('Parametri differenti: usa una nuova cartella per il confronto.')
            if args.model_dir and str(Path(args.model_dir).resolve()) != old.config['model_dir']:
                raise ValueError('Cartella modello diversa: usa una nuova cartella esperimento.')
            previous = old.config.get('sentiment_execution', {'device': 'cpu', 'batch_size': None})
            if ((args.device is not None and args.device != previous['device'])
                    or (args.batch_size is not None and args.batch_size != previous.get('batch_size'))):
                raise ValueError('Per cambiare dispositivo o batch usa avvia_analisi.py: conserva e deriva lo studio.')
            log('Esperimento già preparato: ' + str(target))
            return 0
        if target.exists() and any(target.iterdir()):
            raise ValueError('La cartella di destinazione non è vuota e non contiene un esperimento valido.')
        if args.request_budget <= 0:
            raise ValueError('request-budget deve essere positivo.')
        config = {'schema': 1, 'repository': repo, 'observed_until': iso(cutoff(args.as_of)),
                  'created_at': iso(datetime.now(UTC)), 'parameters': parameters(load(args.config) if args.config else None),
                  'request_budget': args.request_budget, 'code_sha256': freeze_sources(),
                  'packages': package_versions(), 'sentiment_backend': 'codebert_se_pretrained',
                  'sentiment_execution': options,
                  'model_dir': str(Path(args.model_dir).resolve() if args.model_dir else ROOT / 'models' / 'codebert_sentiment'),
                  'model_id': 'aieng-lab/codebert-base_sentiment',
                  'model_revision': '247c47235beeb79b7cdcf8cd991215d39acf938c',
                  'method': 'Appunti sulle euristiche: sette indicatori operativi, versione 1.5; contesto sociale storico per gli inattivi e monitoraggio per gli attivi, valutazione senza probabilità non validate',
                  'method_version': '1.5.0',
                  'score_interpretation': 'Quota di indicatori attivi tra quelli valutabili, non probabilità di rage quitting'}
        target.mkdir(parents=True, exist_ok=True)
        dump(target / 'esperimento.json', config)
        dump(target / 'stato.json', {})
        log('Esperimento preparato: ' + str(target))
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        log('ERRORE: ' + str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

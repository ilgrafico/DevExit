"""Avvia gli script 00–08 in sequenza e si ferma al primo errore.

Uso guidato: python avvia_analisi.py
Uso con argomenti: python avvia_analisi.py https://github.com/proprietario/repository
Senza argomenti chiede repository e token e consente di riprendere uno studio.
"""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import webbrowser
from ragequit.common import UTC, load, log, repo_name, sha
from ragequit.runtime import ROOT, Experiment, ensure_token, sources_for_experiment
from ragequit.derivation import upgrade_output, retry_missing_reviews
from ragequit.execution import prepare_execution
from ragequit.pretrained_sentiment import execution_options, select_device
from protezione_rete import PROTECTION_VERSION

STAGES = ['01_estrai_commit.py', '02_raccogli_discussioni.py', '03_unisci_identita.py',
          '04_analizza_tempi.py', '05_analizza_sentiment.py', '06_analizza_interazioni.py',
          '07_classifica_autori.py', '08_genera_report.py']


def invoke(filename, arguments, source_root=None):
    directory = Path(source_root) if source_root is not None else ROOT
    scripts = [str(directory / filename)]
    if filename in STAGES[:2]:
        scripts.insert(0, str(ROOT / 'protezione_rete.py'))
    return subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', *scripts, *arguments]).returncode


def ask_repository():
    if not sys.stdin.isatty():
        raise ValueError('Serve un terminale interattivo per chiedere il repository. '
                         'In alternativa passa il link dopo avvia_analisi.py.')
    while True:
        value = input('Link del repository GitHub da analizzare: ')
        try:
            return repo_name(value)
        except ValueError as exc:
            log(str(exc))


def default_output(repo):
    """Ritrova l'ultimo studio dello stesso repository senza cambiare la sua data."""
    parent = ROOT / 'esperimenti'
    existing = []
    if parent.is_dir():
        for config in parent.glob('*/esperimento.json'):
            try:
                saved = load(config)
                if saved.get('repository', '').casefold() == repo.casefold():
                    existing.append((str(saved.get('created_at', '')), config.parent))
            except (OSError, ValueError, AttributeError):
                continue
    return max(existing, key=lambda entry: entry[0])[1] if existing else parent / repo.replace('/', '_').lower()


def new_output(repo):
    parent = ROOT / 'esperimenti'
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
    return parent / (repo.replace('/', '_').lower() + '_' + stamp)


def select_output(repo, args, interactive):
    output = Path(args.output).resolve() if args.output else default_output(repo)
    if args.nuovo:
        if args.output and output.exists() and any(output.iterdir()):
            raise ValueError('--nuovo richiede una cartella vuota; ometti --output per crearne una automaticamente.')
        return output if args.output else new_output(repo)
    config = output / 'esperimento.json'
    if interactive and config.is_file():
        saved = load(config)
        log('Trovata un’analisi precedente: ' + str(output))
        log('Data di osservazione salvata: ' + str(saved.get('observed_until', 'non disponibile')))
        log('1 — Riprendi la stessa analisi o consulta il report se già completata.')
        log('2 — Inizia una nuova analisi in una cartella distinta.')
        while True:
            choice = input('Scegli 1 o 2 [Invio = 1]: ').strip()
            if choice in ('', '1'):
                return output
            if choice == '2':
                return new_output(repo)
            log('Inserisci 1 oppure 2.')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', nargs='?', help='URL GitHub; se omesso viene richiesto interattivamente')
    parser.add_argument('--output', help='Cartella esperimento; senza questa opzione ritrova l’ultimo studio del repository')
    parser.add_argument('--nuovo', action='store_true', help='Inizia una nuova osservazione senza sovrascrivere gli studi precedenti')
    parser.add_argument('--aggiorna-metodo', action='store_true', help='Deriva il metodo 1.5 sulla stessa osservazione con contesto storico e valutazione spiegata, anche se già completa')
    parser.add_argument('--ritenta-review-mancanti', action='store_true', help='Riprova le review registrate come non recuperabili e ricalcola i risultati')
    parser.add_argument('--as-of', help='Data/timestamp UTC di osservazione, congelata al primo avvio')
    parser.add_argument('--config', help='JSON con le soglie da personalizzare')
    parser.add_argument('--model-dir', help='Cartella del modello pubblico verificato')
    parser.add_argument('--device', choices=('cpu', 'gpu', 'auto'), help='Dispositivo sentiment; default CPU per nuovi studi, conserva la scelta nelle riprese')
    parser.add_argument('--batch-size', type=int, help='Testi per lotto CodeBERT (default: 4 CPU, 16 GPU)')
    parser.add_argument('--token-input', action='store_true', help='Richiede il token anche se già presente nell’ambiente')
    parser.add_argument('--request-budget', type=int, default=4500, help='Massimo di nuove richieste per fase di raccolta')
    parser.add_argument('--no-open', action='store_true', help='Non apre automaticamente il report nel browser')
    args = parser.parse_args(argv)
    try:
        interactive = args.repository is None
        repo = ask_repository() if interactive else repo_name(args.repository)
        output = select_output(repo, args, interactive)
        execution_options(args.device or 'cpu', args.batch_size)
        if args.device in ('gpu', 'auto'):
            import torch
            selected = select_device(torch, args.device)
            log('Dispositivo disponibile per il sentiment: ' + str(selected))
        if args.nuovo and args.aggiorna_metodo:
            raise ValueError('Scegli --nuovo per una nuova osservazione oppure --aggiorna-metodo per la stessa data.')
        config_path = output / 'esperimento.json'
        if config_path.is_file() and load(config_path).get('repository', '').casefold() != repo.casefold():
            raise ValueError('Questa cartella contiene un altro repository.')
        if args.aggiorna_metodo:
            output = upgrade_output(output, force=True)
        if args.device is not None or args.batch_size is not None or (output / 'esperimento.json').is_file():
            output = prepare_execution(output, args.device, args.batch_size)
        if not args.aggiorna_metodo:
            output = upgrade_output(output, force=False)
        source_root = sources_for_experiment(output)
        if source_root != ROOT:
            log('Ripresa con la versione originale conservata del programma, coerente con i dati già raccolti.')
            log('Le regole aggiornate si applicano iniziando una nuova analisi.')
        first = [repo, '--output', str(output), '--request-budget', str(args.request_budget)]
        if source_root == ROOT:
            if args.device is not None:
                first.extend(['--device', args.device])
            if args.batch_size is not None:
                first.extend(['--batch-size', str(args.batch_size)])
        for flag, value in (('--as-of', args.as_of), ('--config', args.config), ('--model-dir', args.model_dir)):
            if value:
                first.extend([flag, value])
        code = invoke('00_prepara_esperimento.py', first, source_root)
        if code:
            return code
        experiment = Experiment(output, source_root=source_root)
        if args.ritenta_review_mancanti:
            retry_missing_reviews(experiment)
        if not experiment.valid(1) or not experiment.valid(2):
            ensure_token(args.token_input, interactive=interactive)
            log('Protezione connessioni attiva: versione ' + PROTECTION_VERSION +
                '; SHA-256 ' + sha((ROOT / 'protezione_rete.py').read_bytes()) +
                '. Ripresa con cache e budget originali.')
        log('Cartella esperimento: ' + str(output))
        log('Data osservazione congelata: ' + experiment.config['observed_until'])
        for stage, filename in enumerate(STAGES, 1):
            log(f'\n[{stage}/8] {filename}')
            code = invoke(filename, ['--esperimento', str(output)], source_root)
            if code:
                log('Analisi interrotta. Ripeti il comando con la stessa cartella; consulta esecuzione.log.')
                return code
        report = output / 'report.html'
        log('\nANALISI COMPLETATA — report: ' + str(report))
        if not args.no_open:
            webbrowser.open(report.as_uri())
        return 0
    except EOFError:
        log('Inserimento annullato. Per riprendere, riesegui il programma.')
        return 130
    except (ValueError, RuntimeError, OSError) as exc:
        log('ERRORE: ' + str(exc))
        return 2
    except KeyboardInterrupt:
        log('Interrotto. La cache è conservata: riesegui lo stesso comando.')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())

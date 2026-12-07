
from __future__ import annotations

import argparse
import getpass
import importlib.metadata
import os
import re
import sys
from pathlib import Path
from datetime import datetime
from . import common
from .common import UTC, dump, load, iso, sha, fingerprint, log

ROOT = Path(__file__).resolve().parents[1]
FILES = {1: '01_commit.json', 2: '02_discussioni.json', 3: '03_dataset.json',
         4: '04_tempi.json', 5: '05_sentiment.json', 6: '06_interazioni.json',
         7: '07_risultati.json', 8: 'report.html'}
DEPENDENCIES = {1: [], 2: [1], 3: [1, 2], 4: [3], 5: [3], 6: [3, 4], 7: [3, 4, 5, 6], 8: [3, 4, 5, 6, 7]}


def source_files(root):
    return sorted(root.glob('*.py')) + sorted((root / 'ragequit').glob('*.py'))


def code_hash(root=None):
    root = Path(root) if root is not None else ROOT
    return fingerprint({str(p.relative_to(root)): sha(p.read_bytes()) for p in source_files(root)})


def freeze_sources():
    """Conserva il codice esatto per riprendere uno studio dopo aggiornamenti."""
    digest = code_hash()
    target = ROOT / 'versioni' / digest
    for source in source_files(ROOT):
        destination = target / source.relative_to(ROOT)
        content = source.read_bytes()
        if destination.exists():
            if destination.read_bytes() != content:
                raise ValueError('La copia conservata del codice è stata modificata: ' + str(destination))
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix('.py.tmp')
            temporary.write_bytes(content)
            temporary.replace(destination)
    if code_hash(target) != digest:
        raise ValueError('Conservazione del codice non riuscita.')
    return digest


def sources_for_experiment(directory):
    config_path = Path(directory) / 'esperimento.json'
    if not config_path.exists():
        return ROOT
    saved = load(config_path).get('code_sha256', '')
    if saved == code_hash():
        return ROOT
    if not isinstance(saved, str) or not re.fullmatch(r'[0-9a-f]{64}', saved):
        raise ValueError('Impronta del codice dell’esperimento non valida.')
    archived = ROOT / 'versioni' / saved
    if not (archived / '00_prepara_esperimento.py').is_file() or code_hash(archived) != saved:
        raise ValueError('La versione originale di questo esperimento non è disponibile o è stata modificata. '
                         'Conserva i dati e scegli una nuova analisi.')
    return archived


def package_versions():
    versions = {}
    for name in ('pydriller', 'scikit-learn', 'langid', 'torch', 'transformers', 'safetensors', 'tokenizers', 'huggingface-hub'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(f'Dipendenza mancante: {name}. Installa requirements.txt.')
    return versions


def ensure_token(force=False, interactive=False):
    """Il token rimane nell'ambiente del processo, mai in argomenti o file."""
    existing = os.environ.get('GITHUB_TOKEN', '').strip()
    if force or interactive or not existing:
        if not sys.stdin.isatty():
            raise RuntimeError('Imposta GITHUB_TOKEN nella tua PowerShell oppure esegui da terminale interattivo.')
        prompt = ('Token GitHub (nascosto; Invio per riutilizzare quello già impostato): '
                  if existing and not force else 'Token GitHub (inserimento nascosto): ')
        while True:
            token = getpass.getpass(prompt).strip()
            if not token and existing and not force:
                return
            if not token or any(c.isspace() for c in token) or any(c in token for c in ('\"', "'")):
                if not interactive:
                    raise ValueError('Token vuoto o con spazi/apici: incollalo senza aggiungere apici.')
                log('Incolla un token non vuoto, senza spazi o apici. Il valore non verrà mostrato.')
                continue
            os.environ['GITHUB_TOKEN'] = token
            return


def cache_provenance(directory, config=None, seen=None):
    
    directory = Path(directory).resolve()
    seen = set() if seen is None else set(seen)
    if directory in seen:
        raise ValueError('La provenienza della cache condivisa contiene un ciclo.')
    seen.add(directory)
    config_path = directory / 'esperimento.json'
    config = load(config_path) if config is None else config
    identity = {'path': str(directory), 'config_sha256': sha(config_path.read_bytes()),
                'code_sha256': config['code_sha256']}
    if config.get('cache_dir') is None:
        if config.get('cache_owner_experiment') is not None:
            raise ValueError('Il proprietario della cache è dichiarabile soltanto per una cache condivisa.')
        return directory / 'cache', identity
    if not isinstance(config['cache_dir'], str):
        raise ValueError('Il percorso della cache condivisa deve essere una stringa assoluta.')
    parent = config.get('parent_experiment')
    if not isinstance(parent, dict) or not isinstance(parent.get('path'), str):
        raise ValueError('Una cache condivisa richiede la provenienza dell’esperimento originale.')
    parent_path, shared = Path(parent['path']), Path(config['cache_dir'])
    if not parent_path.is_absolute() or not shared.is_absolute():
        raise ValueError('I percorsi della provenienza e della cache condivisa devono essere assoluti.')
    parent_path = parent_path.resolve()
    if parent_path == directory:
        raise ValueError('La cache condivisa non corrisponde all’esperimento originale.')
    parent_config_path = parent_path / 'esperimento.json'
    if not parent_config_path.is_file() or sha(parent_config_path.read_bytes()) != parent.get('config_sha256'):
        raise ValueError('La configurazione dell’esperimento originale è mancante o modificata.')
    parent_config = load(parent_config_path)
    if parent_config.get('code_sha256') != parent.get('code_sha256'):
        raise ValueError('La provenienza del codice originale non corrisponde.')
    for field in ('repository', 'observed_until'):
        if config.get(field) != parent_config.get(field):
            raise ValueError('La cache condivisa può essere riutilizzata soltanto per lo stesso repository e la stessa data.')
    # Verifica anche che il codice del padre resti disponibile e integro.
    sources_for_experiment(parent_path)
    effective, owner = cache_provenance(parent_path, parent_config, seen)
    declared_owner = config.get('cache_owner_experiment')
    if declared_owner is None:
        # Compatibilità con 1.2: condivisione soltanto con il padre fisico diretto.
        if effective.resolve() != (parent_path / 'cache').resolve():
            raise ValueError('Una cache condivisa ereditata richiede il proprietario fisico verificato.')
    elif declared_owner != owner:
        raise ValueError('Il proprietario della cache condivisa non corrisponde alla provenienza verificata.')
    if shared.resolve() != effective.resolve():
        raise ValueError('La cache condivisa non corrisponde all’esperimento originale.')
    if not shared.is_dir():
        raise ValueError('La cache condivisa dell’esperimento originale non è disponibile.')
    return shared.resolve(), owner


class Experiment:
    def __init__(self, directory, source_root=None, read_only=False, verify_packages=True):
        self.path = Path(directory).resolve()
        self.config_path = self.path / 'esperimento.json'
        if not self.config_path.is_file():
            raise ValueError('Esperimento non preparato: esegui prima 00_prepara_esperimento.py.')
        self.config = load(self.config_path)
        if self.config.get('schema') != 1:
            raise ValueError('Versione del formato esperimento non supportata.')
        if self.config['code_sha256'] != code_hash(source_root):
            raise ValueError('Il codice è cambiato dopo la preparazione. Crea una nuova cartella esperimento.')
        if not verify_packages and not read_only:
            raise ValueError('La verifica delle dipendenze può essere omessa soltanto per leggere uno snapshot storico.')
        self._historical_readonly = not verify_packages
        if verify_packages and self.config['packages'] != package_versions():
            raise ValueError('Le dipendenze sono cambiate. Crea una nuova cartella esperimento.')
        self.cache, self.cache_owner = cache_provenance(self.path, self.config)
        if self.config.get('cache_dir') is None and not read_only:
            self.cache.mkdir(exist_ok=True)
        if not read_only:
            common.LOG_FILE = self.path / 'esecuzione.log'
        self.state_path = self.path / 'stato.json'

    @property
    def params(self):
        return self.config['parameters']

    def artifact(self, stage):
        return self.path / FILES[stage]

    def state(self):
        return load(self.state_path) if self.state_path.exists() else {}

    def signature(self, stage):
        inputs = {'config': sha(self.config_path.read_bytes())}
        dependencies = ([3] if stage == 6 and self.config.get('method_version') != '1.5.0'
                        else DEPENDENCIES[stage])
        for dep in dependencies:
            if not self.valid(dep):
                raise ValueError(f'Passaggio {dep:02d} mancante o modificato. Rieseguilo prima di {stage:02d}.')
            inputs[str(dep)] = sha(self.artifact(dep).read_bytes())
        return fingerprint(inputs)

    def valid(self, stage):
        record = self.state().get(str(stage))
        if not record or not self.artifact(stage).is_file():
            return False
        try:
            return record['signature'] == self.signature(stage) and record['sha256'] == sha(self.artifact(stage).read_bytes())
        except ValueError:
            return False

    def read(self, stage):
        if not self.valid(stage):
            raise ValueError(f'Output del passaggio {stage:02d} mancante o alterato. Riesegui il passaggio.')
        return load(self.artifact(stage))

    def save(self, stage, value):
        if self._historical_readonly:
            raise ValueError('Snapshot storico in sola lettura: salva soltanto nel nuovo esperimento derivato.')
        signature = self.signature(stage)
        dump(self.artifact(stage), value)
        self.mark(stage, signature)

    def mark(self, stage, signature=None):
        if self._historical_readonly:
            raise ValueError('Snapshot storico in sola lettura: salva soltanto nel nuovo esperimento derivato.')
        record = self.state()
        record[str(stage)] = {'signature': signature or self.signature(stage),
                              'sha256': sha(self.artifact(stage).read_bytes()), 'completed_at': iso(datetime.now(UTC))}
        dump(self.state_path, record)
        log(f'Passaggio {stage:02d} completato: {self.artifact(stage)}')


def stage_cli(stage, description, worker):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--esperimento', required=True, help='Cartella creata dal passaggio 00')
    parser.add_argument('--token-input', action='store_true', help='Richiede nuovamente il token nascosto (solo raccolta)')
    args = parser.parse_args()
    try:
        experiment = Experiment(args.esperimento)
        experiment.signature(stage)
        if experiment.valid(stage):
            log(f'Passaggio {stage:02d} già completo e verificato: riutilizzo il risultato.')
            return 0
        if stage in (1, 2):
            ensure_token(args.token_input)
        worker(experiment)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        log('ERRORE: ' + str(exc))
        return 2
    except KeyboardInterrupt:
        log('Interrotto. Dati già raccolti conservati: ripeti lo stesso comando.')
        return 130
    except EOFError:
        log('Inserimento annullato. Per riprendere, riesegui lo stesso comando.')
        return 130

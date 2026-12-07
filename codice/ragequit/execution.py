
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil

from . import common
from .common import UTC, dump, fingerprint, iso, load, log, sha
from .runtime import Experiment, code_hash, freeze_sources, package_versions, sources_for_experiment
from .pretrained_sentiment import compatible_versions, execution_options, SENTIMENT_PACKAGES


def prepare_execution(directory, device=None, batch_size=None):
    """Deriva solo se richiesto o se cambia la variante CPU/CUDA di PyTorch.

    Il padre viene letto con codice e hash verificati, senza richiedere che la
    variante PyTorch installata sia ancora quella storica. Tutte le altre
    dipendenze devono coincidere. Gli output copiati sono ri-firmati nel figlio.
    """
    directory = Path(directory).resolve()
    path = directory / 'esperimento.json'
    if not path.is_file():
        return directory
    saved = load(path)
    installed = package_versions()
    if device is None and batch_size is None and saved['packages'] == installed:
        return directory
    if not compatible_versions(saved['packages'], installed):
        raise ValueError('Dipendenze incompatibili con lo studio salvato: è ammesso solo il cambio '
                         'di variante CPU/CUDA della stessa versione PyTorch. Ripristina le altre dipendenze.')
    old_options = saved.get('sentiment_execution', {'device': 'cpu', 'batch_size': None})
    options = execution_options(device or old_options['device'],
                                batch_size if batch_size is not None else old_options.get('batch_size'))
    if (saved['packages'] == installed and saved['code_sha256'] == code_hash()
            and saved.get('sentiment_execution') == options):
        return directory
    if saved.get('method_version') != '1.5.0':
        raise ValueError('Per cambiare dispositivo con il programma aggiornato aggiungi --aggiorna-metodo; '
                         'verrà conservato lo studio originale e applicato il metodo 1.5 in una nuova cartella.')
    previous_log = common.LOG_FILE
    try:
        parent = Experiment(directory, source_root=sources_for_experiment(directory),
                            read_only=True, verify_packages=False)
        stages = [stage for stage in range(1, 7) if parent.valid(stage)]
        identity = {'path': str(directory), 'config_sha256': sha(path.read_bytes()),
                    'code_sha256': saved['code_sha256']}
        source_hashes = {str(stage): sha(parent.artifact(stage).read_bytes()) for stage in stages}
        policy = {'version': 1, 'parent': identity, 'execution': options, 'packages': installed,
                  'code_sha256': code_hash(), 'source_artifact_sha256': source_hashes}
        target = directory.with_name(directory.name + '_' + options['device'] + '_' + fingerprint(policy)[:10])
        if (target / 'esperimento.json').is_file():
            child = Experiment(target, read_only=True)
            if child.config.get('execution_derivation') != policy:
                raise ValueError('La cartella della ripresa contiene una configurazione diversa.')
            return target
        if target.exists() and any(target.iterdir()):
            raise ValueError('La cartella della ripresa non è vuota: ' + str(target))
        config = deepcopy(saved)
        legacy = config.get('legacy_sentiment_versions', [])
        # Solo il provider storico CPU senza manifest usava questa identità.
        if 'sentiment_execution' not in saved:
            old_versions = {key: saved['packages'][key] for key in SENTIMENT_PACKAGES}
            if old_versions not in legacy:
                legacy.append(old_versions)
        config.update(created_at=iso(datetime.now(UTC)), code_sha256=freeze_sources(),
                      packages=installed, parent_experiment=identity,
                      sentiment_execution=options, legacy_sentiment_versions=legacy,
                      execution_derivation=policy)
        # La derivazione di esecuzione sostituisce la politica di un'eventuale
        # derivazione metodologica: non dichiara riusi scientifici precedenti.
        config.pop('derivation_policy', None)
        if parent.cache.is_dir():
            config.update(cache_dir=str(parent.cache), cache_owner_experiment=parent.cache_owner)
        else:
            config.pop('cache_dir', None)
            config.pop('cache_owner_experiment', None)
        manual = directory / 'revisione_manuale.csv'
        config.pop('previous_manual_review', None)
        if manual.is_file():
            config['previous_manual_review'] = {'source': str(manual), 'sha256': sha(manual.read_bytes()),
                'copy': 'revisione_manuale_precedente.csv',
                'interpretation': 'Historical annotations; review before transferring human labels.'}
        dump(target / 'esperimento.json', config)
        dump(target / 'stato.json', {})
        child = Experiment(target, read_only=True)
        state = {}
        for stage in stages:
            shutil.copyfile(parent.artifact(stage), child.artifact(stage))
            record = deepcopy(parent.state()[str(stage)])
            record['signature'] = child.signature(stage)
            state[str(stage)] = record
            dump(child.state_path, state)
        if manual.is_file():
            shutil.copyfile(manual, target / 'revisione_manuale_precedente.csv')
        log('Ripresa con dispositivo ' + options['device'] + ': ' + str(target))
        log('Stessa osservazione e stesse euristiche; passaggi verificati riutilizzati: '
            + ', '.join(str(stage) for stage in stages) + '. Cache del sentiment conservata.')
        return target
    finally:
        common.LOG_FILE = previous_log

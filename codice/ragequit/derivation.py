
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil

from . import common
from .common import UTC, dump, fingerprint, iso, load, log, sha
from .coverage import review_gaps
from .runtime import Experiment, freeze_sources, sources_for_experiment, package_versions
from .pretrained_sentiment import compatible_versions, SENTIMENT_PACKAGES

METHOD_VERSION = '1.5.0'
METHOD_DESCRIPTION = ('Appunti sulle euristiche: sette indicatori operativi, versione 1.5; '
                      'contesto sociale storico per gli inattivi e monitoraggio per gli attivi; '
                      'valutazione esplicita senza probabilità non validate')
DERIVATION_PROFILE = 'historical_social_context_and_explained_assessment_v1'


def _historical_experiment(directory):
    saved = load(Path(directory) / 'esperimento.json')
    if not compatible_versions(saved['packages'], package_versions()):
        raise ValueError('Dipendenze incompatibili: ripristina le versioni originali prima della derivazione.')
    return Experiment(directory, source_root=sources_for_experiment(directory),
                      read_only=True, verify_packages=False)


def _updated_parameters(parent):
    parameters = deepcopy(parent.config['parameters'])
    # Dal metodo 1.3 il profilo personale, anche personalizzato, è già esplicito.
    if parent.config.get('method_version') not in ('1.3.0', '1.4.0', METHOD_VERSION):
        parameters['min_active_days'] = 5
    return parameters


def _parent_identity(parent):
    return {'path': str(parent.path),
            'config_sha256': sha(parent.config_path.read_bytes()),
            'code_sha256': parent.config['code_sha256']}


def _matching_child(directory, parent):
    """Una derivazione precedente conserva il proprio codice e i propri dati."""
    saved = load(directory / 'esperimento.json')
    if saved.get('method_version') != METHOD_VERSION or saved.get('parent_experiment') != _parent_identity(parent):
        return False
    if saved.get('parameters') != _updated_parameters(parent):
        return False
    policy = saved.get('derivation_policy', {})
    if policy.get('version') != 1 or policy.get('profile') != DERIVATION_PROFILE:
        return False
    copied = policy.get('source_artifact_sha256')
    if not isinstance(copied, dict):
        return False
    for stage in policy.get('reused_stages', []):
        if (stage not in (1, 2, 3, 4, 5) or not parent.valid(stage)
                or copied.get(str(stage)) != sha(parent.artifact(stage).read_bytes())):
            return False
    if saved.get('packages') != package_versions():
        return False
    for field in ('repository', 'observed_until', 'request_budget',
                  'sentiment_backend', 'model_dir', 'model_id', 'model_revision'):
        if saved.get(field) != parent.config.get(field):
            return False
    Experiment(directory, source_root=sources_for_experiment(directory), read_only=True)
    return True


def _existing_child(parent):
    target = parent.path.with_name(parent.path.name + '_metodo15')
    candidates = [target] + sorted(parent.path.parent.glob(target.name + '_*'), reverse=True)
    for candidate in candidates:
        if not (candidate / 'esperimento.json').is_file():
            continue
        try:
            if _matching_child(candidate, parent):
                return candidate.resolve()
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return None


def _reusable_dataset(parent):
    """Dalla versione 1.2 i dati hanno il contratto delle review mancanti."""
    if parent.config.get('method_version') not in ('1.2.0', '1.3.0', '1.4.0', METHOD_VERSION) or not parent.valid(3):
        return False
    data = parent.read(3)
    if not isinstance(data, dict) or data.get('schema') != 1:
        return False
    meta = data.get('meta')
    if not isinstance(meta, dict):
        return False
    if any(meta.get(field) != parent.config[field] for field in ('repository', 'observed_until')):
        return False
    if (not isinstance(meta.get('complete_in_declared_scope'), bool)
            or not isinstance(meta.get('complete_except_missing_reviews'), bool)
            or not isinstance(meta.get('review_gaps'), list)
            or not isinstance(meta.get('review_coverage'), dict)):
        return False
    try:
        review_gaps(data)
    except (ValueError, TypeError, KeyError):
        return False
    return True


def _reusable_sentiment(parent):
    if not parent.valid(5):
        return False
    sentiment = parent.read(5)
    model = sentiment.get('model', {}) if isinstance(sentiment, dict) else {}
    return bool(isinstance(sentiment, dict) and sentiment.get('schema') == 1
                and sentiment.get('dataset_sha256') == fingerprint(parent.read(3))
                and isinstance(model, dict)
                and model.get('model_id') == parent.config.get('model_id')
                and model.get('model_revision') == parent.config.get('model_revision'))


def _reusable_temporal(parent):
    """Il metodo 1.5 conserva le misure temporali dei metodi 1.3 e 1.4."""
    if parent.config.get('method_version') not in ('1.3.0', '1.4.0', METHOD_VERSION) or not parent.valid(4):
        return False
    temporal = parent.read(4)
    return bool(isinstance(temporal, dict) and temporal.get('schema') == 1
                and temporal.get('dataset_sha256') == fingerprint(parent.read(3))
                and temporal.get('observed_until') == parent.config['observed_until']
                and temporal.get('parameters') == _updated_parameters(parent)
                and isinstance(temporal.get('authors'), dict))


def derive_experiment(parent_directory):
    """Crea o ritrova la versione 1.5 della stessa osservazione.

    Riutilizza i dati grezzi verificati e, dal metodo 1.2, identità e sentiment
    compatibili. Dal metodo 1.3 riutilizza anche i tempi, se invariati.
    Le interazioni, la classificazione e il report vengono ricalcolati.
    I byte e le date di completamento dei risultati copiati restano invariati.
    """
    previous_log = common.LOG_FILE
    try:
        common.LOG_FILE = None
        parent_path = Path(parent_directory).resolve()
        parent = _historical_experiment(parent_path)
        target = parent_path.with_name(parent_path.name + '_metodo15')
        existing = _existing_child(parent)
        if existing is not None:
            return existing
        if target.exists() and any(target.iterdir()):
            stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
            target = parent_path.with_name(target.name + '_' + stamp)
        config = deepcopy(parent.config)
        config.pop('execution_derivation', None)
        if 'sentiment_execution' not in config and all(key in parent.config['packages'] for key in SENTIMENT_PACKAGES):
            legacy = config.setdefault('legacy_sentiment_versions', [])
            versions = {key: parent.config['packages'][key] for key in SENTIMENT_PACKAGES}
            if versions not in legacy:
                legacy.append(versions)
        stages = [stage for stage in (1, 2) if parent.valid(stage)]
        if _reusable_dataset(parent):
            stages.append(3)
            if _reusable_temporal(parent):
                stages.append(4)
            if _reusable_sentiment(parent):
                stages.append(5)
        old_parameters = deepcopy(parent.params)
        config.update({'created_at': iso(datetime.now(UTC)), 'code_sha256': freeze_sources(),
                       'packages': package_versions(),
                       'method_version': METHOD_VERSION, 'method': METHOD_DESCRIPTION,
                       'parameters': _updated_parameters(parent),
                       'parent_experiment': _parent_identity(parent),
                       'derivation_policy': {
                           'version': 1, 'profile': DERIVATION_PROFILE,
                           'parameter_changes': {
                               key: {'previous': old_parameters.get(key), 'current': value}
                               for key, value in _updated_parameters(parent).items()
                               if old_parameters.get(key) != value},
                           'reused_stages': stages,
                           'source_artifact_sha256': {
                               str(stage): sha(parent.artifact(stage).read_bytes()) for stage in stages},
                           'recomputed_stages': [stage for stage in range(1, 9) if stage not in stages],
                           'observation_policy': 'Same repository, cutoff and frozen model; no new observation'}})
        # Un esperimento interrotto prima della prima raccolta può non avere cache.
        # In quel caso la nuova cartella avrà la propria cache, senza toccare il padre.
        if parent.cache.is_dir():
            config['cache_dir'] = str(parent.cache)
            config['cache_owner_experiment'] = deepcopy(parent.cache_owner)
        else:
            config.pop('cache_dir', None)
            config.pop('cache_owner_experiment', None)
        manual = parent.path / 'revisione_manuale.csv'
        if manual.is_file():
            config['previous_manual_review'] = {
                'source': str(manual), 'sha256': sha(manual.read_bytes()),
                'copy': 'revisione_manuale_precedente.csv',
                'interpretation': 'Historical annotations; automatic columns belong to the previous method. '
                                  'Review against the new results before transferring human labels.'}
        target.mkdir(parents=True, exist_ok=True)
        dump(target / 'esperimento.json', config)
        dump(target / 'stato.json', {})
        derived = Experiment(target, read_only=True)
        state = {}
        for stage in stages:
            shutil.copyfile(parent.artifact(stage), derived.artifact(stage))
            record = deepcopy(parent.state()[str(stage)])
            record['signature'] = derived.signature(stage)
            state[str(stage)] = record
            dump(derived.state_path, state)
        if manual.is_file():
            shutil.copyfile(manual, target / 'revisione_manuale_precedente.csv')
        return target.resolve()
    finally:
        common.LOG_FILE = previous_log


def upgrade_output(directory, force=False):
    """Aggiorna automaticamente soltanto raccolte incomplete di metodi vecchi."""
    directory = Path(directory).resolve()
    config_path = directory / 'esperimento.json'
    if not config_path.is_file():
        return directory
    config = load(config_path)
    if config.get('method_version') == METHOD_VERSION:
        return directory
    experiment = _historical_experiment(directory)
    existing = _existing_child(experiment)
    if existing is None and not force and experiment.valid(2):
        return directory
    derived = existing if existing is not None else derive_experiment(directory)
    log('Aggiornamento del metodo in una cartella derivata: ' + str(derived))
    log('Data di osservazione conservata; esiti sui dati osservati con qualità e incertezza esplicite. '
        'Modello e profilo personale del metodo 1.3 conservati; dati verificati e cache disponibile riutilizzati. '
        'Configurazione, stato, log e risultati dell’esperimento originale restano conservati.')
    return derived


def retry_missing_reviews(experiment):
    """Riapre la raccolta quando esistono lacune registrate, usando la stessa cache."""
    if not experiment.valid(2):
        return False
    collection = experiment.read(2)
    if not collection.get('meta', {}).get('review_gaps'):
        return False
    state = experiment.state()
    for stage in range(2, 9):
        state.pop(str(stage), None)
    dump(experiment.state_path, state)
    log('Nuovo tentativo per le review mancanti: i passaggi 02–08 verranno ricalcolati. '
        'Commit, risposte già recuperate e annotazioni manuali conservati.')
    return True

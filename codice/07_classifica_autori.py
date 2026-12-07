"""Passaggio 07: combina i risultati salvati, applica i controlli e spiega l'esito.

Input: passaggi 03–06. Output: 07_risultati.json.
Nessuna probabilità inventata: percentuale di indicatori e copertura sono separate.
"""
from ragequit.common import fingerprint
from ragequit.classification import classify_dataset
from ragequit.runtime import stage_cli


def run(experiment):
    data = experiment.read(3)
    temporal = experiment.read(4)
    sentiment = experiment.read(5)
    social = experiment.read(6)
    if sentiment['dataset_sha256'] != fingerprint(data) or social['dataset_sha256'] != fingerprint(data):
        raise ValueError('Analisi di sentiment/interazioni riferite a un altro dataset.')
    if social['parameters'] != experiment.params:
        raise ValueError('I parametri delle interazioni sono cambiati.')
    if (social.get('reference_policy') != 'author_activity_anchor_v1'
            or social.get('temporal_sha256') != fingerprint(temporal)):
        raise ValueError('Ricalcola le interazioni con i riferimenti temporali del metodo 1.5.')
    results = classify_dataset(data, temporal, sentiment['messages'], experiment.params, social)
    experiment.save(7, {'schema': 1, 'dataset_sha256': fingerprint(data), 'results': results})


if __name__ == '__main__':
    raise SystemExit(stage_cli(7, __doc__, run))

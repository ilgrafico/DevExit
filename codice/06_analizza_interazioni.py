"""Passaggio 06: H5 isolamento, H6 assenza di risposte, H7 sovraccarico.

Input: 03_dataset.json, 04_tempi.json. Output: 06_interazioni.json.
Misura interazioni PR osservate, senza inferire notifiche o emozioni non osservabili.
"""
from ragequit.common import fingerprint
from ragequit.social import analyze_social
from ragequit.runtime import stage_cli


def run(experiment):
    data = experiment.read(3)
    features = analyze_social(data, experiment.params, experiment.read(4))
    features['dataset_sha256'] = fingerprint(data)
    features['parameters'] = experiment.params
    experiment.save(6, features)


if __name__ == '__main__':
    raise SystemExit(stage_cli(6, __doc__, run))

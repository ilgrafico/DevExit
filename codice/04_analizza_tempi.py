"""Passaggio 04: storia personale, pause, ritorni, H1 stagionalità e H2 calo.

Input: 03_dataset.json. Output: 04_tempi.json. Nessuna chiamata di rete.
La mancanza di almeno due stagioni osservabili resta 'non valutabile'.
"""
from ragequit.temporal import analyze_temporal
from ragequit.runtime import stage_cli


def run(experiment):
    data = experiment.read(3)
    features = analyze_temporal(data, experiment.params)
    experiment.save(4, features)


if __name__ == '__main__':
    raise SystemExit(stage_cli(4, __doc__, run))

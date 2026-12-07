"""Passaggio 05: attribuisce il sentiment ai testi utilizzabili entro la data T.

Input: 03_dataset.json. Output: 05_sentiment.json con metadati del modello.
Usa CodeBERT già specializzato nel sentiment software, con revisione e mapping fissati.
I pesi si scaricano una volta; i testi del repository vengono analizzati localmente.
"""
from ragequit.common import dt, fingerprint
from ragequit.sentiment import prepare_messages
from ragequit.pretrained_sentiment import PretrainedSentiment
from ragequit.runtime import stage_cli


def run(experiment):
    data = experiment.read(3)
    options = experiment.config.get('sentiment_execution', {'device': 'cpu', 'batch_size': None})
    model = PretrainedSentiment(experiment.cache / 'sentiment', experiment.config['model_dir'],
                                **options, legacy_versions=experiment.config.get('legacy_sentiment_versions'))
    scored = prepare_messages(data, dt(data['meta']['observed_until']), model)
    experiment.save(5, {'schema': 1, 'dataset_sha256': fingerprint(data),
                        'model': model.meta, 'messages': scored})


if __name__ == '__main__':
    raise SystemExit(stage_cli(5, __doc__, run))

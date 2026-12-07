"""Preparazione opzionale: scarica e verifica CodeBERT prima della raccolta.

Non richiede token GitHub, non addestra un modello e non legge repository.
Il passaggio 05 compie automaticamente la stessa preparazione quando necessaria.
"""
import argparse
from pathlib import Path
from ragequit.pretrained_sentiment import PretrainedSentiment
from ragequit.runtime import ROOT
from ragequit.common import log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', default=str(ROOT / 'models' / 'codebert_sentiment'))
    parser.add_argument('--device', choices=('cpu', 'gpu', 'auto'), default='cpu')
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()
    try:
        model = PretrainedSentiment(Path(args.model_dir).parent / 'verification_cache', args.model_dir,
                                    device=args.device, batch_size=args.batch_size)
        result = model.score('Thank you for the detailed review and the helpful suggestions.')
        if result.get('sentiment_status') != 'ok':
            raise RuntimeError('La verifica di inferenza del modello non è riuscita.')
        log('Modello pronto e inferenza locale verificata: ' + str(Path(args.model_dir).resolve()))
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        log('ERRORE: ' + str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

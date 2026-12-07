"""Recupero delle connessioni interrotte, anche per raccolte con codice congelato.

La protezione ripete soltanto GET fallite prima di completare la risposta.
Le regole di analisi, le risposte già in cache e il budget restano quelli dello
studio. I sorgenti originali conservati in versioni non vengono modificati.
"""
from __future__ import annotations

import argparse
from functools import wraps
from http.client import IncompleteRead, RemoteDisconnected
import importlib
from pathlib import Path
import runpy
from ssl import SSLEOFError
import sys
import time

PROTECTION_VERSION = '1'
RETRY_DELAYS = (2, 4, 8, 16, 30)
DISCONNECTIONS = (RemoteDisconnected, IncompleteRead, ConnectionError, SSLEOFError)


def retry_disconnect(method):
    """I tentativi passano da get, che conta ogni nuova richiesta nel budget."""
    if getattr(method, '_disconnect_protection', False):
        return method

    @wraps(method)
    def protected(api, *args, **kwargs):
        logger = method.__globals__['log']
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                return method(api, *args, **kwargs)
            except DISCONNECTIONS as exc:
                if api.requests >= api.request_budget:
                    raise RuntimeError('Budget richieste raggiunto dopo una connessione interrotta. '
                                       'Cache conservata: ripeti il comando con la stessa cartella esperimento.') from exc
                if attempt == len(RETRY_DELAYS):
                    raise RuntimeError('Connessione interrotta anche dopo 6 tentativi. '
                                       'Le risposte complete sono conservate in cache; '
                                       'ripeti il comando con la stessa cartella esperimento.') from exc
                delay = RETRY_DELAYS[attempt]
                # Solo tipo dell'errore: mai header, token o corpo parziale.
                logger(f'Connessione interrotta ({type(exc).__name__}). '
                       f'Riprovo la stessa richiesta tra {delay} secondi '
                       f'(tentativo {attempt + 2}/6).')
                time.sleep(delay)

    protected._disconnect_protection = True
    return protected


def install(github_module):
    """Applica la stessa protezione alla classe di una versione precedente."""
    github_module.GitHub.get = retry_disconnect(github_module.GitHub.get)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('script', help='Script di raccolta della versione selezionata')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    script = Path(args.script).resolve()
    if script.name not in ('01_estrai_commit.py', '02_raccogli_discussioni.py') or not script.is_file():
        parser.error('Sono ammessi soltanto gli script 01 e 02 esistenti.')
    # Il pacchetto di raccolta deve essere quello dello studio, non quello nuovo.
    sys.path.insert(0, str(script.parent))
    github = importlib.import_module('ragequit.github')
    if Path(github.__file__).resolve().parent != script.parent / 'ragequit':
        raise RuntimeError('Il pacchetto caricato non appartiene alla versione selezionata.')
    install(github)
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name='__main__')
    return 0


if __name__ == '__main__':
    # Evita una seconda istanza quando i nuovi script importano il decoratore.
    sys.modules.setdefault('protezione_rete', sys.modules[__name__])
    raise SystemExit(main())

"""Passaggio 02: issue, PR, commenti e review, paginati senza limite di pagine.

Input: esperimento.json e 01_commit.json. Output: 02_discussioni.json.
Si conserva il numero di PR per collegare risposte e interazioni ai proprietari.
"""
from ragequit.collection import collect_discussions
from ragequit.runtime import stage_cli

if __name__ == '__main__':
    raise SystemExit(stage_cli(2, __doc__, collect_discussions))

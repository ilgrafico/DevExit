"""Passaggio 01: Git completo + PyDriller + associazione SHA/account via GitHub.

Input: esperimento.json. Output: 01_commit.json. Nessuna classificazione.
La raccolta usa lo stesso token sia per Git sia per le API, anche su repo privati.
"""
from ragequit.collection import collect_commits
from ragequit.runtime import stage_cli

if __name__ == '__main__':
    raise SystemExit(stage_cli(1, __doc__, collect_commits))

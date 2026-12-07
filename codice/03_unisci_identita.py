"""Passaggio 03: costruisce un dataset con identità stabili e artefatti collegati.

Unisce solo ID GitHub o email associate in modo univoco, mai nomi somiglianti.
Input: 01_commit.json, 02_discussioni.json. Output: 03_dataset.json.
"""
from ragequit.collection import resolve_identities
from ragequit.runtime import stage_cli

if __name__ == '__main__':
    raise SystemExit(stage_cli(3, __doc__, resolve_identities))

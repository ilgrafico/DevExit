
from __future__ import annotations

from copy import deepcopy
from .common import dt


def review_gaps(data):
    meta = data.get('meta', {})
    gaps = meta.get('review_gaps', [])
    if not isinstance(gaps, list):
        raise ValueError('Il registro delle review mancanti deve essere una lista.')
    if not gaps:
        return []
    if meta.get('complete_in_declared_scope') is True:
        raise ValueError('Copertura review incoerente: una raccolta con lacune non può essere completa.')
    until = dt(meta['observed_until'])
    for gap in gaps:
        try:
            valid = (isinstance(gap, dict) and gap.get('http_status') == 404
                     and isinstance(gap.get('pr_number'), int) and not isinstance(gap['pr_number'], bool)
                     and gap['pr_number'] > 0 and gap.get('unknown_reviewers') is True
                     and dt(gap['possible_start']) <= until and dt(gap['possible_end']) == until)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError('Registro delle review mancanti non valido.') from exc
        if not valid:
            raise ValueError('Registro delle review mancanti non valido.')
    return gaps


def supported_review_partial(data):
    """Sono note SOLO lacune review; gli altri canali devono essere completi."""
    return bool(data.get('meta', {}).get('complete_except_missing_reviews') is True and review_gaps(data))


def intersecting_gaps(gaps, start, end):
    """Intersezione conservativa con (start, end]; start=None non limita a sinistra."""
    return [gap for gap in gaps if dt(gap['possible_start']) <= end
            and (start is None or dt(gap['possible_end']) > start)]


def pr_numbers(gaps):
    return sorted({gap['pr_number'] for gap in gaps})


def mask_criterion(criterion, gaps, reason):
    """Conserva i valori osservati, ma impedisce di contarli come esito certo."""
    if not gaps:
        return criterion
    value = deepcopy(criterion)
    metrics = value['metrics']
    metrics.setdefault('observed_available', criterion['available'])
    metrics.setdefault('observed_triggered', criterion['triggered'])
    metrics.setdefault('observed_reason', criterion.get('reason', ''))
    metrics['missing_review_prs'] = sorted(set(metrics.get('missing_review_prs', [])) | set(pr_numbers(gaps)))
    value.update(available=False, triggered=None, reason=reason)
    return value

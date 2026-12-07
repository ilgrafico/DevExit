"""H3/H4 e combinazione dichiarata delle sette euristiche degli appunti.

Il conteggio degli indicatori attivi NON è una probabilità di rage quitting.
H5-H7 descrivono il contesto; da soli non attribuiscono rabbia o abbandono.
"""
from __future__ import annotations

import collections
import statistics
from copy import deepcopy
from .common import DAY, dt, iso, clean_text, fingerprint
from .coverage import review_gaps, supported_review_partial, intersecting_gaps, pr_numbers as gap_pr_numbers, mask_criterion

TEXT_DEFAULTS = {'final_negative_threshold': .15, 'trend_messages': 9, 'trend_window': 3,
                 'trend_delta': .2, 'trend_negative_threshold': .6,
                 'trend_stable_windows': 2, 'trend_max_age_days': 180}


def _observed_criterion(criterion):
    """Restore observed evidence from a previously masked social artifact."""
    restored = deepcopy(criterion)
    metrics = restored.get('metrics', {})
    if 'observed_available' in metrics:
        restored['available'] = bool(metrics['observed_available'])
        restored['triggered'] = metrics.get('observed_triggered') if restored['available'] else None
        restored['reason'] = metrics.get('observed_reason',
                                        'Indicatore calcolato sulle sole interazioni osservate; dati incompleti.')
    return restored


def _counts(heuristics):
    known = sum(bool(h['available']) for h in heuristics.values())
    active = sum(bool(h['available'] and h['triggered']) for h in heuristics.values())
    return active, known


def _evaluable(label):
    return not label.startswith(('non_valutabile', 'escluso', 'fuori_coorte', 'storia_insufficiente'))


def text_heuristics(messages, temporal, params, until, pr_numbers):
    anchor = dt(temporal['last_activity']) if temporal.get('inactive') else until
    texts = sorted((m for m in messages if dt(m['at']) <= anchor and clean_text(m.get('text', ''))
                    and (m.get('kind') in ('pull_request', 'review', 'review_comment') or
                         (m.get('kind') == 'issue_comment' and m.get('thread_number') in pr_numbers))),
                   key=lambda m: (m['at'], m['id']))
    latest = texts[-1] if texts else None
    available = bool(latest and latest.get('sentiment_status') == 'ok')
    h3 = {'available': available, 'triggered': latest['p_negative'] > params['final_negative_threshold'] if available else None,
          'reason': 'Ultimo testo in una PR, senza sostituirlo con un testo precedente se non valutabile.',
          'metrics': {'threshold': params['final_negative_threshold'],
                      'p_negative': latest.get('p_negative') if available else None,
                      'predicted_label': latest.get('label') if available else None,
                      'p_neutral': latest.get('p_neutral') if available else None,
                      'p_positive': latest.get('p_positive') if available else None,
                      'message_at': latest['at'] if latest else None,
                      'age_at_anchor_days': (anchor-dt(latest['at'])).total_seconds()/86400 if latest else None,
                      'url': latest.get('url') if latest else None}}
    window = [m for m in texts if anchor - DAY * params['trend_max_age_days'] < dt(m['at']) <= anchor]
    window = window[-params['trend_messages']:]
    scored = [m for m in window if m.get('sentiment_status') == 'ok']
    coverage = len(scored) / len(window) if window else 0
    n = params['trend_window']
    # Non eliminiamo testi mancanti per creare artificialmente una sequenza favorevole.
    blocks = [window[i:i+n] for i in range(len(window)-n+1)]
    means = [statistics.mean(m['p_negative'] for m in block)
             for block in blocks if len(block) == n and all(m.get('sentiment_status') == 'ok' for m in block)]
    valid = len(window) == params['trend_messages'] and len(means) == len(blocks) and coverage == 1
    triggered = (means[0] <= 1-params['trend_negative_threshold'] and
                 all(mean >= params['trend_negative_threshold'] for mean in means[-params['trend_stable_windows']:]) and
                 means[-1]-means[0] >= params['trend_delta'] and
                 all(b >= a for a, b in zip(means, means[1:]))) if valid else None
    h4 = {'available': valid, 'triggered': triggered,
          'reason': 'Medie mobili sui messaggi PR: partenza poco negativa, aumento coerente, ultime finestre stabilmente negative.',
          'metrics': {'anchor': iso(anchor), 'messages': len(window), 'required_messages': params['trend_messages'],
                      'coverage': coverage, 'rolling_window': n, 'stable_windows_required': params['trend_stable_windows'], 'negative_means': means,
                      'latest_message_at': window[-1]['at'] if window else None,
                      'last_window_start_at': window[-n]['at'] if len(window) >= n else None,
                      'last_window_age_days': (anchor-dt(window[-n]['at'])).total_seconds()/86400 if len(window) >= n else None,
                      'delta': means[-1]-means[0] if valid else None}}
    h4['metrics'].update(delta_threshold=params['trend_delta'],
                         negative_threshold=params['trend_negative_threshold'],
                         max_age_days=params['trend_max_age_days'])
    if valid:
        failed = []
        if means[0] > 1-params['trend_negative_threshold']:
            failed.append('la prima finestra è già troppo negativa')
        if means[-1]-means[0] < params['trend_delta']:
            failed.append('l’aumento è inferiore alla soglia')
        if any(b < a for a, b in zip(means, means[1:])):
            failed.append('le medie non crescono in modo coerente')
        if any(mean < params['trend_negative_threshold'] for mean in means[-params['trend_stable_windows']:]):
            failed.append('le ultime finestre non sono tutte sopra la soglia negativa')
        h4['reason'] = ('Tutte le condizioni del deterioramento sono soddisfatte.' if not failed else
                        'Condizioni non soddisfatte: ' + '; '.join(failed) + '.')
    else:
        h4['reason'] = ('Servono tutti i messaggi richiesti, in ordine, e un sentiment utilizzabile per ciascuno; '
                        'la sequenza osservata non soddisfa questi requisiti.')
    evidence = [{'id': m['id'], 'at': m['at'], 'url': m.get('url', ''), 'p_negative': m['p_negative'],
                 'excerpt': m.get('clean_text', clean_text(m.get('text', '')))[:800]}
                for m in scored]
    if available and latest['id'] not in {e['id'] for e in evidence}:
        evidence.append({'id': latest['id'], 'at': latest['at'], 'url': latest.get('url', ''),
                         'p_negative': latest['p_negative'], 'excerpt': latest.get('clean_text', '')[:800]})
    return h3, h4, evidence


def classify_dataset(data, temporal_data, scored_messages, params, social_data):
    if temporal_data['dataset_sha256'] != fingerprint(data) or temporal_data['parameters'] != params:
        raise ValueError('Analisi temporale riferita a dati o parametri diversi.')
    until = dt(data['meta']['observed_until'])
    gaps = review_gaps(data)
    scoped_partial = supported_review_partial(data)
    if temporal_data['observed_until'] != iso(until):
        raise ValueError('Date di osservazione incompatibili.')
    raw = {m['id']: m for m in data['messages'] if dt(m['at']) <= until}
    if len(scored_messages) != len(raw) or {m['id'] for m in scored_messages} != set(raw):
        raise ValueError('Il sentiment non copre esattamente gli artefatti osservati.')
    for message in scored_messages:
        if any(message.get(field) != raw[message['id']].get(field) for field in ('actor', 'at', 'kind', 'text', 'thread_number')):
            raise ValueError('Metadati del sentiment diversi dagli artefatti originali.')
    expected_actors = {x['actor'] for x in data['commits'] + data['messages'] if dt(x['at']) <= until}
    if set(temporal_data['authors']) != expected_actors:
        raise ValueError('Analisi temporale incompleta: insieme degli autori diverso.')
    by_actor = collections.defaultdict(list)
    for m in scored_messages:
        by_actor[m['actor']].append(m)
    pr_numbers = {p['number'] for p in data.get('pull_requests', [])}
    results = []
    for key, t in sorted(temporal_data['authors'].items()):
        actor = data['actors'][key]
        h3, h4, evidence = text_heuristics(by_actor[key], t, params, until, pr_numbers)
        social = social_data['authors'].get(key, {})
        unavailable = {'available': False, 'triggered': None, 'reason': 'Dati insufficienti', 'metrics': {}}
        observed_hs = {'H1': deepcopy(t['h1']), 'H2': deepcopy(t['h2']),
                       'H3': deepcopy(h3), 'H4': deepcopy(h4)}
        for code in ('H5', 'H6', 'H7'):
            observed_hs[code] = deepcopy(social.get('observed_' + code.lower())) if social.get('observed_' + code.lower()) else _observed_criterion(social.get(code.lower(), unavailable))
        hs = {'H1': deepcopy(t['h1']), 'H2': deepcopy(t['h2']), 'H3': h3, 'H4': h4,
              'H5': deepcopy(social.get('h5', unavailable)), 'H6': deepcopy(social.get('h6', unavailable)),
              'H7': deepcopy(social.get('h7', unavailable))}
        reasons = []
        timely_last = h3['available'] and h3['metrics']['age_at_anchor_days'] <= params['recent_days']
        timely_trend = h4['available'] and h4['metrics']['last_window_age_days'] <= params['recent_days']
        temporal_signal = bool(hs['H1']['triggered'] or hs['H2']['triggered'])
        if actor.get('bot'):
            label = 'escluso_bot'
        elif not t['commits']:
            label = 'fuori_coorte_senza_commit'
        elif not data['meta']['complete_in_declared_scope'] and not scoped_partial:
            label = 'non_valutabile_raccolta_parziale'
            reasons.append('Raccolta incompleta: la mancanza di dati non prova inattività.')
        elif actor.get('identity') != 'github_user_id' or temporal_data['identity_coverage'] < params['min_identity_coverage']:
            label = 'non_valutabile_identita'
            reasons.append('Identità non risolta oppure copertura complessiva insufficiente.')
        elif data['meta'].get('repo_archived'):
            label = 'non_valutabile_progetto_archiviato'
        elif temporal_data['project_dormant']:
            label = 'non_valutabile_progetto_inattivo'
        elif not t['cadence'].get('eligible'):
            label = 'storia_insufficiente'
            reasons.append(t['cadence'].get('eligible_reason', 'Storia personale insufficiente per stimare la frequenza.'))
        elif t['other_activity']:
            label = 'attivo_in_altre_attivita'
            reasons.append('Non produce commit recenti ma continua altre attività osservate.')
        elif t['inactive'] and ((h3['triggered'] and timely_last) or (h4['triggered'] and timely_trend)):
            label = 'candidato_abbandono_con_segnali_negativi'
            reasons.append('Assenza oltre la soglia personale e negatività PR prossima all’ultima attività. Da verificare nel contesto.')
        elif t['inactive']:
            label = 'inattivo_causa_non_determinabile'
            reasons.append('Assenza prolungata; mancano segnali testuali sufficienti per attribuirne la causa.')
        elif temporal_signal and h4['triggered'] and timely_trend:
            label = 'segnale_precoce_da_verificare'
            reasons.append('Anomalia stagionale/calo corretto per stagione e deterioramento del sentiment; esito futuro ignoto.')
        elif temporal_signal or t['slowed']:
            label = 'rallentamento_senza_evidenza_testuale'
            reasons.append('Rallentamento osservato; combinazione temporale e testuale non raggiunta.')
        else:
            label = 'nessun_segnale_combinato'
        observed_label = label
        observed_reasons = list(reasons)
        observed_timely_last, observed_timely_trend = bool(timely_last), bool(timely_trend)
        anchor = dt(h4['metrics']['anchor'])
        activity_gaps = intersecting_gaps(gaps, dt(t['last_activity']) if t.get('last_activity') else None, until)
        # Una review ignota potrebbe spostare anche l'anchor dell'autore inattivo.
        # I valori diagnostici restano calcolati all'anchor osservato originale.
        text_reference = until if t['inactive'] and activity_gaps else anchor
        text_gaps = intersecting_gaps(gaps, None, text_reference)
        h3 = mask_criterion(h3, text_gaps,
                            'Review mancanti con revisori ignoti: non è determinabile quale sia l’ultimo testo '
                            'PR dell’autore. Il messaggio e il sentiment mostrati sono quelli osservati.')
        h4 = mask_criterion(h4, intersecting_gaps(gaps, anchor - DAY * params['trend_max_age_days'], text_reference),
                            'Review mancanti: la sequenza completa dei messaggi non è determinabile. '
                            'Le medie mobili mostrate sono calcolate solo sui testi osservati.')
        hs['H3'], hs['H4'] = h3, h4
        timely_last = bool(h3['available'] and h3['metrics']['age_at_anchor_days'] <= params['recent_days'])
        timely_trend = bool(h4['available'] and h4['metrics']['last_window_age_days'] <= params['recent_days'])
        structural_exclusion = label.startswith(('escluso', 'fuori_coorte', 'storia_insufficiente',
                                                  'non_valutabile_identita', 'non_valutabile_progetto_archiviato',
                                                  'non_valutabile_raccolta_parziale'))
        uncertain_conclusion = (scoped_partial and not structural_exclusion and
                                ((t['inactive'] and activity_gaps)
                                 or (temporal_data['project_dormant'] and not temporal_data.get('project_dormancy_determinable', False))
                                 or (not t['other_activity'] and not t['inactive'] and temporal_signal
                                     and h4['metrics'].get('missing_review_prs'))))
        if uncertain_conclusion:
            label = 'non_valutabile_review_mancanti'
            reasons = ['Le review non recuperate potrebbero modificare l’attività o i messaggi dell’autore. '
                       'La categoria ricavata dai dati osservati è provvisoria; manca evidenza per una conclusione finale.']
        affected_prs = set(gap_pr_numbers(activity_gaps + text_gaps))
        for criterion in hs.values():
            affected_prs.update(criterion.get('metrics', {}).get('missing_review_prs', []))
        quality_note = ('Valutazione provvisoria sui dati osservati: le review non recuperate potrebbero cambiare '
                        'attività, testi o interazioni. La categoria descrive le evidenze osservate; '
                        'non stima la probabilità di rage quitting.' if uncertain_conclusion else
                        'Review mancanti: la categoria resta determinabile, mentre alcuni indicatori sono non valutabili.'
                        if affected_prs else '')
        if h3['triggered'] and not timely_last:
            reasons.append('Ultimo testo negativo troppo distante dall’ultima attività: non basta per classificare un abbandono conflittuale.')
        if h4['triggered'] and not timely_trend:
            reasons.append('Il deterioramento storico è presente, ma la finestra finale dei messaggi è troppo distante '
                           'dalla data di riferimento: non viene usato per segnalare abbandono o rischio attuale.')
        if not hs['H1']['available'] or not hs['H2']['available']:
            reasons.append('Stagionalità non interamente valutabile; non è stata supposta assente.')
        robust_label, robust_reasons, robust_hs = label, list(reasons), deepcopy(hs)
        robust_active, robust_known = _counts(robust_hs)
        observed_active, observed_known = _counts(observed_hs)
        observed_score = round(100 * observed_active / observed_known, 1) if _evaluable(observed_label) and observed_known else None
        robust_score = round(100 * robust_active / robust_known, 1) if _evaluable(robust_label) and robust_known else None
        if uncertain_conclusion:
            # L'esito utile per lo studio usa le evidenze disponibili. La
            # valutazione con tutte le maschere resta consultabile a parte.
            label, reasons, hs = observed_label, list(observed_reasons), deepcopy(observed_hs)
            timely_last, timely_trend = observed_timely_last, observed_timely_trend
            if hs['H3']['triggered'] and not timely_last:
                reasons.append('Ultimo testo negativo troppo distante dall’ultima attività osservata: non basta per classificare un abbandono conflittuale.')
            if hs['H4']['triggered'] and not timely_trend:
                reasons.append('Il deterioramento storico è presente, ma la finestra finale dei messaggi è troppo distante dalla data di riferimento osservata.')
            if not hs['H1']['available'] or not hs['H2']['available']:
                reasons.append('Stagionalità non interamente valutabile; non è stata supposta assente.')
            reasons.append('Esito provvisorio sui dati osservati: le review mancanti potrebbero modificarlo.')
            assessment_status = 'provisional_incomplete_reviews'
        elif not _evaluable(label):
            assessment_status = 'not_evaluable'
        elif affected_prs:
            assessment_status = 'determinate_with_incomplete_review_evidence'
        else:
            assessment_status = 'determinate'
        active, known = _counts(hs)
        support = sum(bool(hs[h]['available'] and hs[h]['triggered']) for h in ('H5', 'H6', 'H7'))
        evaluable = _evaluable(label)
        row = {k: v for k, v in t.items() if k not in ('h1', 'h2')}
        row.update(actor=key, login=actor.get('login', ''), author_names=actor.get('author_names', []),
                   classification=label, reasons=reasons, heuristics=hs, evidence=evidence,
                   observed_classification=observed_label, observed_reasons=observed_reasons,
                   observed_heuristics=observed_hs,
                   robust_classification=robust_label, robust_reasons=robust_reasons, robust_heuristics=robust_hs,
                   assessment_status=assessment_status,
                   assessment_presentation='categorical_v1',
                   social_reference=deepcopy(social.get('reference', {})),
                   decision_trace={'evaluable': evaluable, 'inactive': bool(t['inactive']),
                                   'other_activity': bool(t['other_activity']),
                                   'personal_absence_threshold_days': t.get('cadence', {}).get('absence_threshold'),
                                   'timely_h3': bool(hs['H3']['available'] and hs['H3']['triggered'] and timely_last),
                                   'timely_h4': bool(hs['H4']['available'] and hs['H4']['triggered'] and timely_trend),
                                   'text_proximity_days': params['recent_days'],
                                   'temporal_signal': temporal_signal,
                                   'social_role': 'context_only', 'probability_estimated': False},
                   observed_score_percent=observed_score, observed_active_count=observed_active,
                   observed_available_count=observed_known, observed_coverage_percent=round(100*observed_known/7, 1),
                   robust_score_percent=robust_score, robust_active_count=robust_active,
                   robust_available_count=robust_known, robust_coverage_percent=round(100*robust_known/7, 1),
                   review_data_uncertain=bool(uncertain_conclusion), review_evidence_incomplete=bool(affected_prs),
                   missing_review_prs=sorted(affected_prs), data_quality_note=quality_note,
                   final_message_recent=bool(timely_last), final_trend_window_recent=bool(timely_trend),
                   robust_final_message_recent=bool(robust_hs['H3']['available'] and robust_hs['H3']['metrics']['age_at_anchor_days'] <= params['recent_days']),
                   robust_final_trend_window_recent=bool(robust_hs['H4']['available'] and robust_hs['H4']['metrics']['last_window_age_days'] <= params['recent_days']),
                   requires_manual_review=bool(uncertain_conclusion or label in ('candidato_abbandono_con_segnali_negativi', 'segnale_precoce_da_verificare')),
                   heuristic_compliance_percent=round(100*active/known, 1) if evaluable and known else None,
                   heuristic_active_count=active, heuristic_available_count=known, heuristic_total=7,
                   heuristic_coverage_percent=round(100*known/7, 1), social_support_count=support,
                   scoring_explanation='100 × indicatori attivi / indicatori valutabili, tutti di pari peso. Non è una probabilità né determina da solo la categoria.',
                   paper_inspired_proxy=(t.get('all_activity_gap_days', 0) >= 90 and bool(h3['triggered'])) if h3['available'] and data['meta']['complete_in_declared_scope'] else None)
        results.append(row)
    return results

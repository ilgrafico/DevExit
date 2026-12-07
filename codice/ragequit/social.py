"""H5-H7
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from statistics import median
from copy import deepcopy
import math
from .common import fingerprint
from .coverage import review_gaps, supported_review_partial, intersecting_gaps, pr_numbers, mask_criterion

UTC = timezone.utc
DAY = timedelta(days=1)
SOCIAL_DEFAULTS = {
    "social_window_days": 30,
    "social_baseline_days": 180,
    "social_pr_history_days": 180,
    "social_min_commits": 5,
    "social_max_outgoing": 2,
    "social_min_prs": 3,
    "social_response_delay_days": 7,
    "social_ignore_days": 14,
    "social_ignored_share": 0.5,
    "social_closed_unmerged_share": 0.5,
    "social_overload_min_incoming": 10,
    "social_overload_min_baseline": 3,
    "social_overload_ratio": 2.0,
    "social_slowdown_fraction": 0.5,
}


def validate_social_parameters(params):

    p = dict(SOCIAL_DEFAULTS, **{k: v for k, v in params.items() if k in SOCIAL_DEFAULTS})
    integer_keys = ("social_window_days", "social_baseline_days", "social_pr_history_days",
                    "social_min_commits", "social_max_outgoing", "social_min_prs",
                    "social_overload_min_incoming", "social_overload_min_baseline")
    for key, value in p.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Parametro non numerico/finito: {key}")
        if key in integer_keys and int(value) != value:
            raise ValueError(f"Il parametro {key} deve essere intero")
        if key == "social_max_outgoing":
            if value < 0:
                raise ValueError(f"Il parametro {key} non può essere negativo")
        elif value <= 0:
            raise ValueError(f"Il parametro {key} deve essere maggiore di zero")
    for key in ("social_ignored_share", "social_closed_unmerged_share", "social_slowdown_fraction"):
        if p[key] > 1:
            raise ValueError(f"Il parametro {key} deve essere nell'intervallo (0, 1]")
    if p["social_overload_ratio"] <= 1:
        raise ValueError("social_overload_ratio deve essere maggiore di 1")
    if p["social_pr_history_days"] < p["social_ignore_days"]:
        raise ValueError("La storia delle PR deve coprire almeno social_ignore_days")
    return p


def _date(value):
    if not value:
        return None
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    except (TypeError, ValueError, OverflowError):
        return None


def _number(value):
    try:
        return int(value) if value is not None and not isinstance(value, bool) else None
    except (TypeError, ValueError):
        return None


def _criterion(available, triggered, reason, metrics):
    return {"available": bool(available), "triggered": bool(triggered) if available else None,
            "reason": reason, "metrics": metrics}


def analyze_social(data, params, temporal_data=None):
    
    p = validate_social_parameters(params)
    meta = data.get("meta", {})
    until = _date(meta.get("observed_until") or meta.get("cutoff"))
    if until is None:
        raise ValueError("Manca una data di osservazione valida per le euristiche sociali")
    profiles = {}
    if temporal_data is not None:
        if (temporal_data.get('dataset_sha256') != fingerprint(data)
                or temporal_data.get('parameters') != params
                or _date(temporal_data.get('observed_until')) != until):
            raise ValueError('Contesto temporale sociale riferito a dati, parametri o data diversi.')
        profiles = temporal_data['authors']
    recent_start = until - DAY * p["social_window_days"]
    peak_start = recent_start - DAY * p["social_window_days"]
    baseline_start = peak_start - DAY * p["social_baseline_days"]
    pr_start = until - DAY * p["social_pr_history_days"]
    actors = data.get("actors", {})
    gaps = review_gaps(data)
    complete = meta.get("complete_in_declared_scope") is True or supported_review_partial(data)
    prs_known = "pull_requests" in data
    commits = defaultdict(list)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    all_responses = defaultdict(list)
    all_unknown_responses = defaultdict(list)
    prs_by_actor = defaultdict(list)
    prs = {}
    for commit in data.get("commits", []):
        at = _date(commit.get("at"))
        if at is not None and at <= until:
            commits[commit.get("actor")].append(at)
    for item in data.get("pull_requests", []):
        at, number = _date(item.get("created_at")), _number(item.get("number"))
        if at is None or at > until or number is None:
            continue
        row = dict(item, _created=at, number=number)
        prs[number] = row
        prs_by_actor[row.get("actor")].append(row)
        outgoing[row.get("actor")].append(at)
    seen = set()
    for message in data.get("messages", []):
        number = _number(message.get("thread_number"))
        at, actor_id = _date(message.get("at")), message.get("actor")
        pr = prs.get(number)
        
        if (not pr or at is None or at > until or at < pr["_created"]
                or message.get("kind") in ("pull_request", "pr", "pr_body", "issue", "issue_body")):
            continue
        identity = (message.get("kind"), str(message.get("id")))
        if message.get("id") is not None:
            if identity in seen:
                continue
            seen.add(identity)
        if actor_id not in actors or actors[actor_id].get("identity") in ("deleted", "unknown"):
            all_unknown_responses[number].append(at)
            continue
        if actors[actor_id].get("bot"):
            continue
        outgoing[actor_id].append(at)
        if actor_id != pr.get("actor"):
            all_responses[number].append(at)
            incoming[pr.get("actor")].append(at)
    result = {}
    for actor_id, actor in actors.items():
        profile = profiles.get(actor_id, {})
        retrospective = bool(profile.get('inactive') and profile.get('cadence', {}).get('eligible'))
        anchor = _date(profile.get('last_activity')) if retrospective else until
        if anchor is None or anchor > until:
            raise ValueError('Ultima attività non valida per il contesto storico delle interazioni.')
        recent_start = anchor - DAY * p['social_window_days']
        peak_start = recent_start - DAY * p['social_window_days']
        baseline_start = peak_start - DAY * p['social_baseline_days']
        pr_start = anchor - DAY * p['social_pr_history_days']
        stamp = lambda d: d.isoformat().replace('+00:00', 'Z')
        anchor_gaps = intersecting_gaps(gaps, anchor, until) if retrospective else []
        reference = {'mode': 'retrospective' if retrospective else 'monitoring',
                     'anchor': stamp(anchor), 'observed_until': stamp(until),
                     'anchor_determinable': not bool(anchor_gaps),
                     'recent_start_exclusive': stamp(recent_start), 'recent_end_inclusive': stamp(anchor),
                     'overload_peak_start_exclusive': stamp(peak_start), 'overload_peak_end_inclusive': stamp(recent_start),
                     'overload_baseline_start_exclusive': stamp(baseline_start), 'overload_baseline_end_inclusive': stamp(peak_start),
                     'pr_history_start_exclusive': stamp(pr_start), 'response_observation_end': stamp(anchor),
                     'response_policy': 'Only responses by anchor; PR age must be at least maturity_days. '
                                        'Later responses and immature PRs cannot prove silence at the anchor.',
                     'h7_policy': 'Peak and decline precede anchor; current absence is not counted again.'}
        common_metrics = {'reference_mode': reference['mode'], 'reference_at': stamp(anchor),
                          'observation_at': stamp(until), 'anchor_determinable': not bool(anchor_gaps)}
        reason_unavailable = ("Account automatico escluso." if actor.get("bot") else
                              "Raccolta incompleta: non è possibile interpretare l'assenza di interazioni." if not complete else
                              "Metadati delle pull request non presenti nel dataset." if not prs_known else None)
        dates, authored = commits[actor_id], prs_by_actor[actor_id]
        # PR e risposte sono valutate come osservabili entro la data dell'autore.
        responses = defaultdict(list, {pr['number']: [at for at in all_responses[pr['number']] if at <= anchor]
                                       for pr in authored})
        unknown_responses = defaultdict(list, {pr['number']: [at for at in all_unknown_responses[pr['number']] if at <= anchor]
                                               for pr in authored})
        immature_prs = [pr for pr in authored if anchor - DAY * p['social_ignore_days'] < pr['_created'] <= anchor]
        recent_commits = sum(recent_start < d <= anchor for d in dates)
        peak_commits = sum(peak_start < d <= recent_start for d in dates)
        recent_outgoing = sum(recent_start < d <= anchor for d in outgoing[actor_id])
        mature_all = [pr for pr in authored if pr_start < pr["_created"] <= anchor - DAY * p["social_ignore_days"]]
        unknown_response_prs = [pr for pr in mature_all if unknown_responses[pr["number"]] and not responses[pr["number"]]]
        mature_prs = [pr for pr in mature_all if pr not in unknown_response_prs]
        recent_mature = [pr for pr in mature_prs if pr["_created"] > recent_start]
        ignored = [pr for pr in mature_prs if not responses[pr["number"]]]
        recent_ignored = [pr for pr in recent_mature if not responses[pr["number"]]]
        delays = [(min(responses[pr["number"]]) - pr["_created"]).total_seconds() / 86400
                  for pr in mature_prs if responses[pr["number"]]
                  and (not unknown_responses[pr["number"]]
                       or min(unknown_responses[pr["number"]]) >= min(responses[pr["number"]]))]
        closed = [pr for pr in mature_prs if _date(pr.get("closed_at")) is not None
                  and not pr.get("state_at_cutoff_uncertain")
                  and "merged_at" in pr and (pr["merged_at"] is None or _date(pr["merged_at"]) is not None)
                  and pr["_created"] <= _date(pr["closed_at"]) <= anchor]
        unmerged = [pr for pr in closed if _date(pr.get("merged_at")) is None or _date(pr["merged_at"]) > anchor]
        ignored_share = len(ignored) / len(mature_prs) if mature_prs else None
        unmerged_share = len(unmerged) / len(closed) if closed else None
        recent_ignored_share = len(recent_ignored) / len(recent_mature) if recent_mature else None
        low_outgoing = recent_outgoing <= p["social_max_outgoing"]
        isolated_prs = len(recent_mature) >= p["social_min_prs"] and recent_ignored_share >= p["social_ignored_share"]
        h5_available = reason_unavailable is None and recent_commits >= p["social_min_commits"]
        h5_metrics = {**common_metrics, 'window_start': stamp(recent_start), 'window_end': stamp(anchor),
                      "window_days": p["social_window_days"], "recent_commits": recent_commits,
                      "outgoing_pr_communications": recent_outgoing, "mature_recent_prs": len(recent_mature),
                      "unresponded_recent_prs": len(recent_ignored), "unresponded_recent_share": recent_ignored_share,
                      "low_outgoing": low_outgoing, "isolated_prs": isolated_prs,
                      "min_commits": p["social_min_commits"], "max_outgoing": p["social_max_outgoing"],
                      'min_prs': p['social_min_prs'], 'unresponded_threshold': p['social_ignored_share']}
        h5 = _criterion(h5_available, low_outgoing or isolated_prs,
                        reason_unavailable or ("Pochi commit recenti per valutare l'isolamento durante un'attività tecnica consistente."
                        if not h5_available else "Attività tecnica consistente associata a poche comunicazioni su PR o PR senza risposte."
                        if low_outgoing or isolated_prs else "L'attività tecnica recente è accompagnata da interazioni su PR."), h5_metrics)
        h6_available = reason_unavailable is None and len(mature_prs) >= p["social_min_prs"]
        median_delay = median(delays) if delays else None
        slow_response = len(delays) >= p["social_min_prs"] and median_delay >= p["social_response_delay_days"]
        often_ignored = bool(mature_prs) and ignored_share >= p["social_ignored_share"]
        often_unmerged = len(closed) >= p["social_min_prs"] and unmerged_share >= p["social_closed_unmerged_share"]
        h6_metrics = {**common_metrics, 'window_start': stamp(pr_start), 'window_end': stamp(anchor),
                      'min_prs': p['social_min_prs'], 'immature_prs_excluded': len(immature_prs),
                      "history_days": p["social_pr_history_days"], "maturity_days": p["social_ignore_days"],
                      "mature_prs": len(mature_prs), "unknown_response_prs": len(unknown_response_prs),
                      "uncertain_pr_states": sum(bool(pr.get("state_at_cutoff_uncertain")) for pr in mature_all),
                      "unresponded_prs": len(ignored), "unresponded_share": ignored_share,
                      "responded_prs": len(delays), "median_first_response_days": median_delay,
                      "closed_prs": len(closed), "closed_without_merge": len(unmerged), "closed_unmerged_share": unmerged_share,
                      "slow_response": slow_response, "often_ignored": often_ignored, "often_unmerged": often_unmerged,
                      "first_response_threshold_days": p["social_response_delay_days"],
                      "unresponded_threshold": p["social_ignored_share"], "unmerged_threshold": p["social_closed_unmerged_share"]}
        h6 = _criterion(h6_available, slow_response or often_ignored or often_unmerged,
                        reason_unavailable or ("PR mature insufficienti per stimare il tempo di risposta o le quote di mancata risposta."
                        if not h6_available else "Risposte lente, assenza di risposta entro il riferimento o chiusure senza merge raggiungono almeno una soglia."
                        if slow_response or often_ignored or often_unmerged else "Nessuna delle soglie di ritardo, mancata risposta o chiusura senza merge è raggiunta."), h6_metrics)
        peak_incoming = sum(peak_start < d <= recent_start for d in incoming[actor_id])
        baseline_incoming = sum(baseline_start < d <= peak_start for d in incoming[actor_id])
        baseline_per_window = baseline_incoming * p["social_window_days"] / p["social_baseline_days"]
        overload_ratio = peak_incoming / baseline_per_window if baseline_per_window else None
        slowdown_fraction = recent_commits / peak_commits if peak_commits else None
        h7_available = (reason_unavailable is None and baseline_incoming >= p["social_overload_min_baseline"]
                        and peak_commits >= p["social_min_commits"])
        h7_trigger = (h7_available and peak_incoming >= p["social_overload_min_incoming"]
                      and overload_ratio >= p["social_overload_ratio"] and slowdown_fraction <= p["social_slowdown_fraction"])
        h7_metrics = {**common_metrics, 'window_start': stamp(baseline_start), 'window_end': stamp(anchor),
                      'peak_start': stamp(peak_start), 'peak_end': stamp(recent_start),
                      'decline_start': stamp(recent_start), 'decline_end': stamp(anchor),
                      'min_baseline_incoming': p['social_overload_min_baseline'], 'min_peak_commits': p['social_min_commits'],
                      "window_days": p["social_window_days"], "baseline_days": p["social_baseline_days"],
                      "baseline_incoming": baseline_incoming, "baseline_incoming_per_window": baseline_per_window,
                      "peak_incoming": peak_incoming, "incoming_ratio": overload_ratio,
                      "peak_window_commits": peak_commits, "recent_commits": recent_commits,
                      "commit_fraction_after_peak": slowdown_fraction, "incoming_ratio_threshold": p["social_overload_ratio"],
                      "min_peak_incoming": p["social_overload_min_incoming"], "max_commit_fraction": p["social_slowdown_fraction"]}
        h7 = _criterion(h7_available, h7_trigger,
                        reason_unavailable or ("Storia di interazioni o attività tecnica prima del possibile calo insufficiente."
                        if not h7_available else "Picco di interazioni esterne su PR proprie seguito da un calo dei commit."
                        if h7_trigger else "Non è osservata la sequenza picco di interazioni seguito da rallentamento alle soglie scelte."), h7_metrics)
        # Conservare l'esito sui dati effettivamente ricevuti prima di applicare
        # le maschere di incertezza. Serve alla valutazione provvisoria e non
        # cambia la copertura dichiarata della raccolta.
        observed_social = {"observed_h5": deepcopy(h5), "observed_h6": deepcopy(h6),
                           "observed_h7": deepcopy(h7)}
        # Mancano identità e tempi delle review: un autore potrebbe aver scritto
        # su qualunque PR incompleta. I dati in ingresso sono localizzabili solo
        # quando l'identità del proprietario della PR è risolta.
        outgoing_gaps = intersecting_gaps(gaps, recent_start, anchor)
        own_gaps = [gap for gap in gaps if gap['pr_number'] not in prs
                    or prs[gap['pr_number']].get('actor') == actor_id]
        isolation_gaps = [gap for gap in own_gaps
                          if recent_start < _date(gap['possible_start']) <= anchor - DAY * p['social_ignore_days']
                          and not responses[gap['pr_number']]]
        if h5_available and (outgoing_gaps or isolation_gaps):
            # Un ramo OR certo mantiene l'esito; poche comunicazioni osservate
            # non dimostrano poche comunicazioni totali quando mancano review.
            outgoing_value = None if low_outgoing and outgoing_gaps else low_outgoing
            isolation_value = None if isolation_gaps else isolated_prs
            branches = (outgoing_value, isolation_value)
            certain = True if True in branches else False if all(v is False for v in branches) else None
            h5['metrics'].update(low_outgoing_determinable=outgoing_value is not None,
                                 isolated_prs_determinable=isolation_value is not None,
                                 missing_review_prs=pr_numbers(outgoing_gaps + isolation_gaps))
            if certain is None:
                h5 = mask_criterion(h5, outgoing_gaps + isolation_gaps,
                                    'Review mancanti: poche comunicazioni o PR senza risposta non sono determinabili. '
                                    'I conteggi mostrati riguardano solo le interazioni osservate.')
            else:
                h5['triggered'] = certain
                h5['reason'] = ('Esito conservato perché un ramo della regola è certo anche con le review mancanti. '
                                'I conteggi delle interazioni restano quelli osservati.')
        radio_gaps = [gap for gap in own_gaps
                      if pr_start < _date(gap['possible_start']) <= anchor - DAY * p['social_ignore_days']]
        h6 = mask_criterion(h6, radio_gaps,
                            'Review mancanti su PR potenzialmente proprie: silenzio radio e primo tempo di risposta '
                            'non sono determinabili. Le misure mostrate sono osservate e provvisorie.')
        overload_gaps = intersecting_gaps(own_gaps, baseline_start, recent_start)
        h7 = mask_criterion(h7, overload_gaps,
                            'Review mancanti nelle finestre del possibile picco o della baseline: il rapporto '
                            'di interazioni non è determinabile. I conteggi mostrati sono osservati.')
        if anchor_gaps:
            reason = ('Le review ignote potrebbero spostare l’ultima attività e tutte le finestre storiche. '
                      'Il contesto mostrato è riferito all’ultima attività osservata e resta provvisorio.')
            h5, h6, h7 = (mask_criterion(h, anchor_gaps, reason) for h in (h5, h6, h7))
        result[actor_id] = {"h5": h5, "h6": h6, "h7": h7, 'reference': reference, **observed_social}
    stamp = lambda d: d.isoformat().replace("+00:00", "Z")
    recent_start = until - DAY * p['social_window_days']
    peak_start = recent_start - DAY * p['social_window_days']
    baseline_start = peak_start - DAY * p['social_baseline_days']
    return {"authors": result, "parameters": p, "observed_until": stamp(until),
            'reference_policy': 'author_activity_anchor_v1' if temporal_data is not None else 'snapshot_legacy',
            'temporal_sha256': fingerprint(temporal_data) if temporal_data is not None else None,
            "windows": {"recent_start_exclusive": stamp(recent_start), "recent_end_inclusive": stamp(until),
                        "overload_peak_start_exclusive": stamp(peak_start), "overload_peak_end_inclusive": stamp(recent_start),
                        "overload_baseline_start_exclusive": stamp(baseline_start), "overload_baseline_end_inclusive": stamp(peak_start)},
            "interpretation": "Proxy operativi sperimentali H5-H7, non misure validate dei community smells del paper. "
                              "Interazioni osservate: aperture, commenti e review su PR; esclusi bot e autointerazioni in ingresso. "
                              "Per gli inattivi ammessi si esamina il periodo precedente all’ultima attività osservata; "
                              "per gli altri il periodo precedente a T. Nessun evento successivo al riferimento è usato. "
                              "Chiusure senza merge e ritardi non dimostrano frustrazione né causalità."}

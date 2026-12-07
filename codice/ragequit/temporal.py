from __future__ import annotations

import calendar
import collections
from datetime import datetime, timedelta
import json
import math
import statistics

from .common import DAY, UTC, dt, iso, sha
from .coverage import review_gaps, intersecting_gaps, pr_numbers


DEFAULTS = {
    "history_days": 365, "min_active_days": 5, "min_history_span": 90,
    "min_absence": 90, "gap_multiplier": 3.0, "slowdown_ratio": 2.0,
    "recent_days": 30, "min_identity_coverage": 0.8,
    "season_min_years": 2, "seasonal_gap_min_samples": 3,
    "seasonal_std_multiplier": 1.0, "slowdown_window_days": 30,
    "slowdown_min_prior_commits": 5, "slowdown_drop_fraction": 0.5,
}


def parameters():
    return dict(DEFAULTS)


def validate_parameters(values, allow_extra=False):
    """Restituisce una copia completa; rifiuta errori di battitura e NaN."""
    if not isinstance(values, dict):
        raise ValueError("I parametri devono essere un oggetto JSON.")
    unknown = set(values) - set(DEFAULTS)
    if unknown and not allow_extra:
        raise ValueError("Parametri sconosciuti: " + ", ".join(sorted(unknown)))
    result = dict(DEFAULTS, **values)
    unit_interval = {"min_identity_coverage", "slowdown_drop_fraction"}
    for name in DEFAULTS:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Parametro numerico non valido: {name}")
        if isinstance(DEFAULTS[name], int) and not isinstance(value, int):
            raise ValueError(f"Il parametro {name} deve essere intero.")
        if name in unit_interval:
            if not 0 <= value <= 1:
                raise ValueError(f"Il parametro {name} deve essere tra 0 e 1.")
        elif name == "seasonal_std_multiplier":
            if value < 0:
                raise ValueError(f"Il parametro {name} non puo' essere negativo.")
        elif value <= 0:
            raise ValueError(f"Il parametro {name} deve essere positivo.")
    if result["season_min_years"] < 2:
        raise ValueError("Servono almeno due anni comparabili per la stagionalita'.")
    if result["seasonal_gap_min_samples"] < 2:
        raise ValueError("Servono almeno due pause completate per la deviazione standard.")
    return result


def dataset_sha256(data):
    """Identifica esattamente l'input, indipendentemente dall'ordine delle chiavi."""
    return sha(json.dumps(data, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8"))


def quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (values[high] - values[low]) * (pos - low)


def cadence(dates, params):
    """Separa ammissione sulla storia osservata e baseline della frequenza.

    La finestra recente termina all'ultimo commit, senza la pausa corrente.
    Se non basta a stimare una frequenza si conservano tutti i giorni storici,
    comprese le pause seguite da un ritorno. Queste pause possono aumentare la
    soglia personale: ammettere un autore non implica trattarlo come regolare.
    """
    history = sorted({d.date() for d in dates})

    def profile(days):
        span = (days[-1] - days[0]).days if days else 0
        months = len({(d.year, d.month) for d in days})
        sufficient = (len(days) >= params["min_active_days"]
                      and span >= params["min_history_span"] and months >= 3)
        return {"active_days": len(days), "span_days": span,
                "active_months": months, "sufficient": sufficient}

    historical = profile(history)
    latest = history[-1] if history else None
    recent = [d for d in history if (latest - d).days <= params["history_days"]]
    recent_profile = profile(recent)
    days = recent if recent_profile["sufficient"] else history
    baseline = profile(days)
    requirements = {"min_active_days": params["min_active_days"],
                    "min_span_days": params["min_history_span"],
                    "min_active_months": 3}
    reasons = []
    if historical["active_days"] < requirements["min_active_days"]:
        reasons.append(f"{historical['active_days']} giorni attivi, richiesti almeno {requirements['min_active_days']}")
    if historical["span_days"] < requirements["min_span_days"]:
        reasons.append(f"{historical['span_days']} giorni di durata, richiesti almeno {requirements['min_span_days']}")
    if historical["active_months"] < requirements["min_active_months"]:
        reasons.append(f"{historical['active_months']} mesi attivi, richiesti almeno {requirements['min_active_months']}")
    result = {"eligible": historical["sufficient"],
              "eligible_reason": ("Storia osservata sufficiente per la valutazione della frequenza."
                                  if historical["sufficient"] else "Storia osservata insufficiente: " + "; ".join(reasons) + "."),
              "requirements": requirements,
              "history_active_days": historical["active_days"],
              "history_span_days": historical["span_days"],
              "history_active_months": historical["active_months"],
              "active_days": baseline["active_days"], "span_days": baseline["span_days"],
              "active_months": baseline["active_months"],
              "baseline_source": "recent365" if recent_profile["sufficient"] else "fullhistory",
              "baseline_window_days": params["history_days"],
              "baseline_start": iso(datetime.combine(days[0], datetime.min.time(), UTC)) if days else None,
              "baseline_end": iso(datetime.combine(days[-1], datetime.min.time(), UTC)) if days else None,
              "baseline_reason": ("La finestra personale recente soddisfa i requisiti della frequenza."
                                  if recent_profile["sufficient"] else
                                  "La finestra personale recente non soddisfa i requisiti: si conserva la storia completa."),
              "recent_profile_sufficient": recent_profile["sufficient"],
              "recent_profile": recent_profile,
              "cadence_supported": historical["sufficient"]}
    gaps = [(b - a).days for a, b in zip(days, days[1:])]
    result["baseline_gap_samples"] = len(gaps)
    result["baseline_completed_gaps_days"] = gaps
    if not historical["sufficient"]:
        # Le poche date disponibili non giustificano una soglia personale.
        return result
    median = statistics.median(gaps)
    p90 = quantile(gaps, 0.9)
    trend_ratio = None
    if len(gaps) >= 8:
        trend_ratio = statistics.median(gaps[-3:]) / statistics.median(gaps[-13:-3])
    result.update({"median_gap": median, "p90_gap": p90, "recent_gap_ratio": trend_ratio,
                   "absence_threshold": max(params["min_absence"], params["gap_multiplier"] * median, 1.5 * p90),
                   "warning_threshold": max(30.0, 1.5 * median, p90)})
    return result


def _next_month(value):
    return value.replace(year=value.year + 1, month=1) if value.month == 12 else value.replace(month=value.month + 1)


def _complete_months(start, end):
    """Mesi interamente compresi tra il primo commit e la fine della baseline."""
    cursor = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if cursor < start:
        cursor = _next_month(cursor)
    while _next_month(cursor) <= end:
        yield cursor, _next_month(cursor)
        cursor = _next_month(cursor)


def _seasonal_rates(dates, baseline_end):
    if not dates:
        return {}, {}
    counts = collections.Counter((d.year, d.month) for d in dates if d < baseline_end)
    samples = collections.defaultdict(list)
    years = collections.defaultdict(list)
    for start, end in _complete_months(dates[0], baseline_end):
        samples[start.month].append(counts[(start.year, start.month)] / (end - start).days)
        years[start.month].append(start.year)
    return {month: statistics.mean(values) for month, values in samples.items()}, dict(years)


def _expected_count(start, end, rates):
    """Integra il tasso giornaliero storico; conserva anche frazioni di giorno."""
    total = 0.0
    current = start
    while current < end:
        month_end = _next_month(current.replace(day=1, hour=0, minute=0, second=0, microsecond=0))
        stop = min(month_end, end)
        total += rates.get(current.month, 0.0) * ((stop - current).total_seconds() / 86400)
        current = stop
    return total


def seasonal_h1(dates, until, params):
    metrics = {"month": until.month, "std_multiplier": params["seasonal_std_multiplier"],
               "minimum_years": params["season_min_years"], "minimum_gaps": params["seasonal_gap_min_samples"]}
    result = {"available": False, "triggered": None, "reason": "Storia stagionale insufficiente.", "metrics": metrics}
    if len(dates) < 2:
        return result
    dates = sorted(dates)
    # La pausa corrente non entra nel massimo storico e non crea mesi a zero.
    full_months = [(a, b) for a, b in _complete_months(dates[0], dates[-1]) if a.month == until.month]
    qualifying_years = sorted({a.year for a, _ in full_months})
    daily = sorted({d.date() for d in dates})
    gaps = []
    for left, right in zip(daily, daily[1:]):
        if any(left < end.date() and right > start.date() for start, end in full_months):
            gaps.append((right - left).days)
    all_gaps = [(right - left).total_seconds() / 86400 for left, right in zip(dates, dates[1:])]
    metrics.update({"comparable_years": qualifying_years, "completed_gap_samples": len(gaps),
                    "mean_intercommit_days": statistics.mean(all_gaps) if all_gaps else None,
                    "current_commit_gap_days": (until - dates[-1]).total_seconds() / 86400})
    if len(qualifying_years) < params["season_min_years"] or len(gaps) < params["seasonal_gap_min_samples"]:
        return result
    deviation = statistics.stdev(gaps)
    limit = max(gaps) + params["seasonal_std_multiplier"] * deviation
    triggered = metrics["current_commit_gap_days"] > limit
    metrics.update({"historical_max_gap_days": max(gaps), "historical_gap_std_days": deviation,
                    "absence_threshold_days": limit, "sample_definition": "completed_daily_gaps_intersecting_comparable_month"})
    return {"available": True, "triggered": triggered,
            "reason": "Pausa superiore alla soglia personale per il mese corrente." if triggered else "Pausa entro la soglia personale per il mese corrente.",
            "metrics": metrics}


def seasonal_h2(dates, until, params):
    window = DAY * params["slowdown_window_days"]
    recent_start, baseline_start = until - window, until - window * 2
    current_n = sum(recent_start < d <= until for d in dates)
    previous_n = sum(baseline_start < d <= recent_start for d in dates)
    raw_drop = 1 - current_n / previous_n if previous_n else None
    metrics = {"window_days": params["slowdown_window_days"], "recent_commits": current_n,
               "previous_commits": previous_n, "raw_drop_fraction": raw_drop,
               "minimum_prior_commits": params["slowdown_min_prior_commits"],
               "drop_threshold": params["slowdown_drop_fraction"], "baseline_end": iso(baseline_start)}
    result = {"available": False, "triggered": None, "reason": "Storia stagionale insufficiente.", "metrics": metrics}
    if not dates:
        return result
    # Solo mesi conclusi prima delle DUE finestre confrontate evitano leakage.
    rates, years = _seasonal_rates(sorted(dates), min(baseline_start, max(dates)))
    months = set()
    cursor = baseline_start
    while cursor < until:
        months.add(cursor.month)
        cursor = min(_next_month(cursor.replace(day=1, hour=0, minute=0, second=0, microsecond=0)), until)
    metrics["comparable_years_by_month"] = {str(m): years.get(m, []) for m in sorted(months)}
    if any(len(years.get(m, [])) < params["season_min_years"] for m in months):
        return result
    expected_prior = _expected_count(baseline_start, recent_start, rates)
    expected_recent = _expected_count(recent_start, until, rates)
    metrics.update({"expected_previous_commits": expected_prior, "expected_recent_commits": expected_recent})
    if previous_n < params["slowdown_min_prior_commits"]:
        result["reason"] = "Troppi pochi commit nella finestra precedente per stimare un calo."
        return result
    if expected_prior <= 0 or expected_recent <= 0:
        result["reason"] = "Aspettativa stagionale nulla: calo corretto non stimabile."
        return result
    adjusted_drop = 1 - (current_n / expected_recent) / (previous_n / expected_prior)
    metrics["seasonally_adjusted_drop_fraction"] = adjusted_drop
    triggered = raw_drop >= params["slowdown_drop_fraction"] and adjusted_drop >= params["slowdown_drop_fraction"]
    return {"available": True, "triggered": triggered,
            "reason": "Calo dei commit oltre la soglia, anche dopo la correzione stagionale." if triggered else "Calo insufficiente o compatibile con la stagionalita'.",
            "metrics": metrics}


def analyze_temporal(data, params):
    params = validate_parameters(params, allow_extra=True)
    until = dt(data["meta"]["observed_until"])
    gaps = review_gaps(data)
    actors = data["actors"]
    commits_by_actor, messages_by_actor = collections.defaultdict(list), collections.defaultdict(list)
    for item in data["commits"]:
        if dt(item["at"]) <= until:
            if item["actor"] not in actors:
                raise ValueError("Commit con autore assente dall'anagrafica: " + item["actor"])
            commits_by_actor[item["actor"]].append(item)
    for item in data["messages"]:
        if dt(item["at"]) <= until:
            if item["actor"] not in actors:
                raise ValueError("Messaggio con autore assente dall'anagrafica: " + item["actor"])
            messages_by_actor[item["actor"]].append(item)
    all_commits = [c for group in commits_by_actor.values() for c in group]
    mapped = sum(actors[c["actor"]].get("identity") == "github_user_id" for c in all_commits)
    coverage = mapped / len(all_commits) if all_commits else 0.0
    observed_times = [dt(c["at"]) for c in all_commits] + [dt(m["at"]) for group in messages_by_actor.values() for m in group]
    dormant = bool(observed_times and (until - max(observed_times)).total_seconds() / 86400 >= params["min_absence"])
    authors = {}
    for key in sorted(actors):
        commits, messages = commits_by_actor[key], messages_by_actor[key]
        if not commits and not messages:
            continue
        actor = actors[key]
        result = {"actor": key, "login": actor.get("login", ""), "name": actor.get("name", ""),
                  "identity": actor.get("identity"), "bot": bool(actor.get("bot")),
                  "commits": len(commits), "messages": len(messages), "identity_coverage": coverage,
                  "observed_until": iso(until), "cadence": cadence([], params),
                  "inactive": False, "other_activity": False, "slowed": False,
                  "observed_returns_after_long_gap": []}
        dates = sorted(dt(c["at"]) for c in commits)
        result["h1"] = seasonal_h1(dates, until, params)
        result["h2"] = seasonal_h2(dates, until, params)
        if dates:
            last_commit = dates[-1]
            last_activity = max([last_commit] + [dt(m["at"]) for m in messages])
            gap_commit = (until - last_commit).total_seconds() / 86400
            gap_all = (until - last_activity).total_seconds() / 86400
            cad = cadence(dates, params)
            threshold = cad.get("absence_threshold", params["min_absence"])
            inactive = gap_commit >= threshold and gap_all >= threshold
            other_activity = gap_commit >= threshold and gap_all < threshold
            slowed = gap_commit >= cad.get("warning_threshold", 30) or (cad.get("recent_gap_ratio") or 0) >= params["slowdown_ratio"]
            result.update({"first_commit": iso(dates[0]), "last_commit": iso(last_commit), "last_activity": iso(last_activity),
                           "commit_gap_days": round(gap_commit, 4), "all_activity_gap_days": round(gap_all, 4),
                           "cadence": cad, "inactive": inactive, "other_activity": other_activity, "slowed": slowed,
                           "fixed_90day_absence": gap_all >= 90})
            uncertain_activity = intersecting_gaps(gaps, last_activity, until)
            result.update({"inactive_from_observed_data": inactive,
                           "activity_absence_determinable": not inactive or not uncertain_activity,
                           "last_activity_is_observed": True,
                           "activity_gap_bounds_days": {"minimum": 0.0 if uncertain_activity else round(gap_all, 4),
                                                        "maximum": round(gap_all, 4)},
                           "missing_review_prs": pr_numbers(uncertain_activity)})
            daily = sorted({d.date() for d in dates})
            for i in range(1, len(daily)):
                prefix = cadence([datetime.combine(d, datetime.min.time(), UTC) for d in daily[:i]], params)
                gap = (daily[i] - daily[i - 1]).days
                if prefix.get("eligible") and gap >= prefix["absence_threshold"]:
                    result["observed_returns_after_long_gap"].append({"last_before_gap": str(daily[i - 1]), "returned_on": str(daily[i]), "gap_days": gap})
        authors[key] = result
    return {"schema": 1, "observed_until": iso(until), "dataset_sha256": dataset_sha256(data),
            "parameters": params, "identity_coverage": coverage, "project_dormant": dormant,
            "project_dormancy_determinable": not dormant or not intersecting_gaps(gaps, max(observed_times) if observed_times else None, until),
            "authors": authors,
            "method": "Appunti: H1 massimo storico mensile + k*deviazione standard; H2 calo30/30 corretto per tassi mensili storici. Soglie operative configurabili, non stime del paper."}

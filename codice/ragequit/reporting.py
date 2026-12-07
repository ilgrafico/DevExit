
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
import json
import math
from .explanations import explain_criterion

HEURISTIC_NAMES = {
    "H1": "Deviazione dalla frequenza storica", "H2": "Rallentamento dei commit",
    "H3": "Sentiment dell'ultimo messaggio", "H4": "Deterioramento del sentiment",
    "H5": "Isolamento nelle interazioni", "H6": "Tempi e assenza di risposta",
    "H7": "Interazioni intense seguite da rallentamento",
}
CATEGORY_NAMES = {
    "candidato_abbandono_con_segnali_negativi": "Possibile abbandono con segnali negativi",
    "possibile_rage_quit": "Possibile rage quit da verificare",
    "possibile_abbandono": "Possibile abbandono da verificare",
    "possible_abandonment": "Possibile abbandono da verificare",
    "segnale_precoce_da_verificare": "Segnale di rischio da verificare",
    "rischio_rage_quit": "Segnale di rischio da verificare", "early_risk": "Segnale di rischio da verificare",
    "inattivo_causa_non_determinabile": "Inattività: causa non determinabile",
    "rallentamento_senza_evidenza_testuale": "Rallentamento senza evidenza testuale sufficiente",
    "attivo_in_altre_attivita": "Attivo in altre attività raccolte",
    "nessun_segnale_combinato": "Nessun segnale combinato",
    "storia_insufficiente": "Storia insufficiente",
    "escluso_bot": "Account automatico escluso",
    "fuori_coorte_senza_commit": "Fuori coorte: nessun commit osservato",
    "non_valutabile_raccolta_parziale": "Non valutabile: raccolta incompleta",
    "non_valutabile_identita": "Non valutabile: identità non risolta",
    "non_valutabile_progetto_archiviato": "Non valutabile: progetto archiviato",
    "non_valutabile_progetto_inattivo": "Non valutabile: progetto inattivo",
    "non_valutabile_review_mancanti": "Non valutabile: review non recuperabili",
}
METRIC_NAMES = {
    "predicted_label": "Classe prevalente del modello", "p_neutral": "Punteggio neutro del testo",
    "p_positive": "Punteggio positivo del testo", "delta_threshold": "Aumento minimo richiesto",
    "negative_threshold": "Soglia delle finestre negative", "max_age_days": "Storia dei testi (giorni)",
    "reference_mode": "Tipo di riferimento", "reference_at": "Data di riferimento dell’autore",
    "observation_at": "Fine dell’osservazione", "anchor_determinable": "Riferimento non influenzato da review mancanti",
    "window_start": "Inizio del periodo (escluso)", "window_end": "Fine del periodo (inclusa)",
    "peak_start": "Inizio periodo del picco", "peak_end": "Fine periodo del picco",
    "decline_start": "Inizio periodo del calo", "decline_end": "Fine periodo del calo",
    "min_prs": "PR minime richieste", "immature_prs_excluded": "PR troppo recenti escluse",
    "min_baseline_incoming": "Interazioni minime nella baseline", "min_peak_commits": "Commit minimi nel picco",
    "recent_commits": "Commit recenti", "window_days": "Ampiezza finestra (giorni)",
    "history_days": "Storia osservata (giorni)", "baseline_days": "Baseline (giorni)",
    "outgoing_pr_communications": "Aperture / commenti / review PR in uscita",
    "mature_recent_prs": "PR recenti abbastanza mature", "unresponded_recent_prs": "PR recenti senza risposta",
    "unresponded_recent_share": "Quota PR recenti senza risposta", "low_outgoing": "Poche comunicazioni in uscita",
    "isolated_prs": "PR senza interazioni sopra soglia", "min_commits": "Commit minimi richiesti",
    "max_outgoing": "Soglia massima comunicazioni in uscita", "maturity_days": "Attesa minima PR (giorni)",
    "mature_prs": "PR abbastanza mature", "unresponded_prs": "PR senza risposta umana esterna",
    "unknown_response_prs": "PR con risposta di identità ignota (escluse dalla quota)",
    "uncertain_pr_states": "PR con stato storico non ricostruibile",
    "unresponded_share": "Quota PR senza risposta", "responded_prs": "PR con risposta umana esterna",
    "median_first_response_days": "Mediana attesa prima risposta (giorni)", "closed_prs": "PR chiuse osservate",
    "closed_without_merge": "PR chiuse senza merge", "closed_unmerged_share": "Quota chiuse senza merge",
    "slow_response": "Ritardo sopra soglia", "often_ignored": "Assenza di risposta sopra soglia",
    "often_unmerged": "Chiusure senza merge sopra soglia", "first_response_threshold_days": "Soglia ritardo (giorni)",
    "unresponded_threshold": "Soglia quota senza risposta", "unmerged_threshold": "Soglia quota senza merge",
    "baseline_incoming": "Interazioni in ingresso nella baseline", "baseline_incoming_per_window": "Baseline normalizzata per finestra",
    "peak_incoming": "Interazioni in ingresso prima del possibile calo", "incoming_ratio": "Rapporto interazioni / baseline",
    "peak_window_commits": "Commit prima del possibile calo", "commit_fraction_after_peak": "Rapporto commit recenti / precedenti",
    "incoming_ratio_threshold": "Soglia rapporto interazioni", "min_peak_incoming": "Interazioni minime richieste",
    "max_commit_fraction": "Rapporto massimo commit recenti / precedenti",
    "commit_gap_days": "Giorni senza commit", "all_activity_gap_days": "Giorni senza attività raccolte",
    "p_negative": "Punteggio negativo del testo", "threshold": "Soglia", "available": "Valutabile",
    "triggered": "Criterio attivato", "recent_count": "Conteggio recente", "baseline_count": "Conteggio baseline",
    "month": "Mese dell'anno", "std_multiplier": "Moltiplicatore della deviazione standard",
    "minimum_years": "Anni comparabili minimi", "minimum_gaps": "Pause storiche minime",
    "comparable_years": "Anni comparabili", "completed_gap_samples": "Pause storiche complete",
    "mean_intercommit_days": "Intervallo medio tra commit (giorni)",
    "current_commit_gap_days": "Pausa corrente dai commit (giorni)",
    "historical_max_gap_days": "Massima pausa storica comparabile (giorni)",
    "historical_gap_std_days": "Deviazione standard delle pause (giorni)",
    "absence_threshold_days": "Soglia personale di assenza (giorni)", "sample_definition": "Definizione del campione",
    "previous_commits": "Commit nella finestra precedente", "raw_drop_fraction": "Calo non corretto (frazione)",
    "minimum_prior_commits": "Commit precedenti minimi", "drop_threshold": "Soglia di calo (frazione)",
    "baseline_end": "Fine della storia usata per la stagionalità",
    "comparable_years_by_month": "Anni comparabili per mese", "expected_previous_commits": "Commit precedenti attesi dalla stagione",
    "expected_recent_commits": "Commit recenti attesi dalla stagione",
    "seasonally_adjusted_drop_fraction": "Calo corretto per la stagione (frazione)",
    "message_at": "Data del messaggio", "age_at_anchor_days": "Età del messaggio alla data di riferimento (giorni)",
    "url": "Fonte", "anchor": "Data di riferimento", "messages": "Messaggi osservati",
    "required_messages": "Messaggi richiesti", "coverage": "Quota messaggi valutabili", "block_size": "Messaggi per finestra",
    "rolling_window": "Messaggi per media mobile", "stable_windows_required": "Finestre finali negative richieste",
    "latest_message_at": "Data dell'ultimo messaggio del trend",
    "last_window_start_at": "Inizio dell'ultima finestra del trend",
    "last_window_age_days": "Età dell'ultima finestra alla data di riferimento (giorni)",
    "negative_means": "Punteggi negativi medi delle finestre", "delta": "Aumento del punteggio negativo",
    "observed_triggered": "Criterio sui soli dati osservati (provvisorio)",
    "observed_available": "Valutabile sui soli dati osservati (provvisorio)",
    "missing_review_prs": "PR con review non recuperabili",
}


def _esc(value):
    return escape("" if value is None else str(value), quote=True)


def _number(value):
    return value if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) else None


def _fmt(value, digits=1):
    if value is None:
        return "Non disponibile"
    if isinstance(value, bool):
        return "Sì" if value else "No"
    number = _number(value)
    if number is not None:
        return (str(int(number)) if int(number) == number else f"{number:.{digits}f}").replace(".", ",")
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _safe_github_url(value):
    """Allow actual GitHub HTTPS links only, never credential-bearing URLs."""
    if not isinstance(value, str) or any(ord(c) < 32 for c in value):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme == "https" and parts.hostname == "github.com" and not parts.username
                and not parts.password and parts.port in (None, 443) and "\\" not in value):
            return value
    except ValueError:
        pass
    return None


def _link(value, label):
    url = _safe_github_url(value)
    return f'<a href="{_esc(url)}" rel="noreferrer noopener" target="_blank">{_esc(label)} ↗</a>' if url else _esc(label)


def _api_link(value):
    """Link an API evidence URL without widening the allowlist for author links."""
    if not isinstance(value, str) or any(ord(c) < 32 for c in value) or "\\" in value:
        return _esc(value)
    try:
        parts = urlsplit(value)
        valid = (parts.scheme == "https" and parts.hostname == "api.github.com"
                 and not parts.username and not parts.password and parts.port in (None, 443))
    except ValueError:
        valid = False
    return (f'<a href="{_esc(value)}" rel="noreferrer noopener" target="_blank">{_esc(value)} ↗</a>'
            if valid else _esc(value))


def _review_gap_notice(meta, observed_primary=False):
    gaps = meta.get("review_gaps") or []
    if not gaps:
        return ""
    coverage = meta.get("review_coverage") or {}
    total = coverage.get("pull_requests_total")
    full = coverage.get("pull_requests_complete")
    missing = coverage.get("pull_requests_with_gaps", len({gap.get("pr_number") for gap in gaps}))
    coverage_note = (f"{_esc(_fmt(full))} su {_esc(_fmt(total))} pull request hanno l’elenco delle review completo. "
                     if total is not None and full is not None else "")
    details = []
    for gap in gaps:
        pr = gap.get("pr_number")
        period = f"{_date_label(gap.get('possible_start'))} – {_date_label(gap.get('possible_end'))}"
        details.append(f'''<li><strong>{_link(gap.get("html_url"), f"PR #{pr}")}</strong>
· HTTP {_esc(gap.get("http_status"))} · pagina {_esc(_fmt(gap.get("failed_page")))}
<br>Intervallo possibile delle review mancanti: {_esc(period)}
<br>Risorsa API: {_api_link(gap.get("endpoint"))}
<br>Errore registrato: {_esc(_date_label(gap.get("recorded_at")))}</li>''')
    scope_note = ("Gli altri canali richiesti sono stati raccolti nel perimetro dichiarato. "
                  if meta.get("complete_except_missing_reviews") is True else "")
    assessment_note = ("Il report dà comunque un esito sui dati osservati agli autori ammessi alla valutazione. "
                       "Quando una lacuna potrebbe cambiare la conclusione, l’esito e i criteri osservati sono contrassegnati "
                       "come provvisori. La valutazione conservativa rimane consultabile separatamente."
                       if observed_primary else
                       "Le categorie sui soli dati osservati sono provvisorie e richiedono verifica; per gli autori "
                       "con esito sospeso non viene mostrata una percentuale complessiva.")
    return f'''<div class="notice review-gap-notice"><p><strong>Raccolta con lacune: review non recuperabili.</strong>
{coverage_note}{_esc(_fmt(missing))} pull request hanno review non recuperabili.
Questa è copertura delle pull request, non una percentuale delle review.</p>
<p>{scope_note}Il numero delle review mancanti e i loro autori sono sconosciuti.
Una risposta HTTP 404 non equivale a un elenco vuoto restituito con HTTP 200.
Le review recuperate restano utilizzabili, ma le lacune possono nascondere messaggi, attività o risposte.
L’assenza di dati non diventa evidenza di isolamento o abbandono. I criteri che dipendono dalle lacune
rimangono non valutabili nella valutazione conservativa.</p>
<p>{assessment_note}</p>
<details><summary>Esamina le risorse non recuperabili</summary><ol>{''.join(details)}</ol></details></div>'''


def _date_label(value):
    if not value:
        return "Non disponibile"
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if at.tzinfo is not None:
            at = at.astimezone(timezone.utc)
        return at.strftime("%d/%m/%Y %H:%M UTC")
    except ValueError:
        return str(value)


def _group(row):
    label = str(row.get("classification", row.get("category", "non_valutabile")))
    if "abbandono_con" in label or label in ("possible_abandonment", "possibile_abbandono", "possibile_rage_quit"):
        return "abbandono"
    if "precoce" in label or "rischio" in label or label == "early_risk":
        return "rischio"
    if label.startswith(("non_valutabile", "storia_insufficiente", "escluso", "fuori_coorte")):
        return "non-valutabile"
    return "altri"


def observed_provisional(row):
    """Only an explicit new-method status permits a provisional observed score."""
    return row.get("assessment_status") == "provisional_incomplete_reviews"


def _criteria(row, actor_id, temporal_data, social_data):
    result = {str(k).upper(): v for k, v in row.get("heuristics", {}).items()}
    for source in (temporal_data, social_data):
        profile = (source or {}).get("authors", {}).get(actor_id, {})
        for key, value in profile.items():
            if key.upper() in HEURISTIC_NAMES and isinstance(value, dict):
                result.setdefault(key.upper(), value)
    return result


def _criterion_html(code, criterion, robust=None, provisional=False):
    available = criterion.get("available") is True
    active = criterion.get("triggered") is True and available
    state, caption = ("na", "Non valutabile") if not available else ("on", "Attivata") if active else ("off", "Non attivata")
    metrics = criterion.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {"metrics": metrics}
    values = "".join(f'<div><dt>{_esc(METRIC_NAMES.get(k, k.replace("_", " ")))}</dt><dd>{_link(v, "Apri su GitHub") if k == "url" and _safe_github_url(v) else _esc(_fmt(v, 3))}</dd></div>'
                     for k, v in metrics.items())
    uncertainty_note = (f'<p class="criterion-uncertainty"><strong>Esito sui dati osservati — provvisorio.</strong> '
                        f'{_esc(robust.get("reason") or "Le review ignote possono modificare questo criterio.")}</p>'
                        if provisional and available and isinstance(robust, dict)
                        and robust.get("available") is False else "")
    purpose, reading, limits = explain_criterion(code, criterion)
    return f'''<details class="criterion {state}"><summary><span class="criterion-code">{code}</span>
<span>{HEURISTIC_NAMES[code]}</span><span class="criterion-state">{caption}</span></summary>
<p><strong>Che cosa cerca.</strong> {_esc(purpose)}</p>
<p><strong>Come leggere i dati di questo autore.</strong> {_esc(reading)}</p>
<p><strong>Esito: {caption}.</strong> {_esc(criterion.get("reason") or "Dati insufficienti o criterio non disponibile.")}</p>{uncertainty_note}
<p class="footnote">{_esc(limits)}</p>
<details class="technical"><summary>Tutti i valori del criterio</summary><dl class="metrics">{values}</dl></details></details>'''


def _activity_html(row, temporal_data, params):
    profile = dict((temporal_data or {}).get('authors', {}).get(row.get('actor', ''), {}), **row)
    cad = profile.get('cadence') or {}
    eligible = cad.get('eligible') is True
    threshold = cad.get('absence_threshold') if eligible else None
    state = ('Inattività oltre la soglia personale' if eligible and profile.get('inactive') else
             'Contributi osservati in altre attività' if eligible and profile.get('other_activity') else
             'Soglia di inattività non raggiunta' if eligible else 'Inattività personale non valutabile')
    explanation = ('Entrambe le pause superano o raggiungono la soglia: nei dati raccolti non risultano né commit né altre attività recenti.'
                   if eligible and profile.get('inactive') else
                   'I commit si sono interrotti oltre soglia, ma l’autore ha continuato a partecipare tramite altre attività raccolte.'
                   if eligible and profile.get('other_activity') else
                   'Non sono soddisfatte entrambe le condizioni di assenza oltre soglia.' if eligible else
                   'La storia dei commit non permette di stimare una frequenza personale sufficiente; i tempi osservati da soli non determinano l’abbandono.')
    trace = row.get('decision_trace', {})
    signals = ', '.join(code for code, key in (('H3', 'timely_h3'), ('H4', 'timely_h4')) if trace.get(key)) or 'nessuno'
    combination = ('La valutazione finale non è ammessa: controlla la categoria e i requisiti della storia o della raccolta.'
                   if _group(row) == 'non-valutabile' else
                   f"Indizi testuali attivati e vicini al riferimento: {signals}. "
                   f"La vicinanza richiesta è entro {_fmt(trace.get('text_proximity_days', params.get('recent_days')))} giorni. "
                   'La combinazione inattività + H3 oppure H4 vicino al riferimento segnala un possibile abbandono con indizi negativi. '
                   'Per il rischio precoce servono H1 oppure H2 insieme a H4 vicino al presente, dopo i controlli preliminari. '
                   'H5–H7 aggiungono contesto e non determinano da sole queste categorie.')
    provisional = ('<p class="criterion-uncertainty">La verifica usa le sole attività osservate: review mancanti potrebbero '
                   'contenere una partecipazione più recente e cambiare questa conclusione.</p>'
                   if profile.get('activity_absence_determinable') is False else '')
    return f'''<section class="activity-check"><h4>Controllo di attività · oltre alle 7 euristiche</h4>
<p><strong>{_esc(state)}.</strong> {_esc(explanation)}</p>
<dl class="metrics"><div><dt>Ultimo commit</dt><dd>{_esc(_date_label(profile.get('last_commit')))}</dd></div>
<div><dt>Ultima attività raccolta</dt><dd>{_esc(_date_label(profile.get('last_activity')))}</dd></div>
<div><dt>Pausa dei commit / soglia personale</dt><dd>{_esc(_fmt(profile.get('commit_gap_days')))} / {_esc(_fmt(threshold))} giorni</dd></div>
<div><dt>Pausa di tutte le attività / soglia personale</dt><dd>{_esc(_fmt(profile.get('all_activity_gap_days')))} / {_esc(_fmt(threshold))} giorni</dd></div></dl>
{provisional}<p><strong>Come si arriva alla categoria.</strong> {_esc(combination)}</p>
<p class="footnote">L’attività comprende commit, issue, PR, commenti e review raccolti. Non misura la pubblicazione delle release.
La soglia deriva dalle pause abituali dell’autore: dettagli nella storia personale. Non è un’ottava euristica né una probabilità.</p></section>'''


def _social_reference_html(row):
    ref = row.get('social_reference') or {}
    if not ref:
        return ''
    historical = ref.get('mode') == 'retrospective'
    mode = 'Contesto storico prima dell’ultima attività' if historical else 'Monitoraggio alla data di osservazione'
    explanation = ('L’autore risulta inattivo: H5–H7 esaminano il periodo in cui partecipava ancora al progetto.' if historical else
                   'H5–H7 esaminano le finestre recenti rispetto alla fine della raccolta.')
    return f'''<div class="social-reference"><h4>{mode}</h4><p>{explanation}
Data di riferimento: <strong>{_esc(_date_label(ref.get('anchor')))}</strong>.
Fine dell’osservazione: {_esc(_date_label(ref.get('observed_until')))}.</p>
<p>H5: {_esc(_date_label(ref.get('recent_start_exclusive')))} → riferimento.
H6: {_esc(_date_label(ref.get('pr_history_start_exclusive')))} → riferimento.
H7 confronta baseline, picco e calo, tutti entro il riferimento; le date sono riportate nel criterio.</p>
<p class="footnote">Le finestre escludono il limite iniziale e includono quello finale. Le risposte successive non sono conteggiate.
H1 e H2 restano controlli alla data finale della raccolta; H3 e H4 usano il riferimento testuale dell’autore.</p></div>'''


def history_details(row, temporal_data=None, params=None):
    """Flatten the cohort and cadence evidence without inventing old fields."""
    actor_id = row.get("actor", row.get("id", ""))
    profile = (temporal_data or {}).get("authors", {}).get(actor_id, {})
    cadence = row.get("cadence") or profile.get("cadence") or {}
    if not isinstance(cadence, dict) or "history_active_days" not in cadence:
        return {}
    params = params or {}
    requirements = cadence.get("requirements") or {}
    if not isinstance(requirements, dict):
        requirements = {}
    requirements = {
        "min_active_days": requirements.get("min_active_days", params.get("min_active_days")),
        "min_span_days": requirements.get("min_span_days", params.get("min_history_span")),
        "min_active_months": requirements.get("min_active_months", 3),
    }
    return {
        "history_eligible": cadence.get("eligible"),
        "history_active_days": cadence.get("history_active_days"),
        "history_span_days": cadence.get("history_span_days"),
        "history_active_months": cadence.get("history_active_months"),
        "history_requirements": requirements,
        "history_eligible_reason": cadence.get("eligible_reason"),
        "recent_profile_sufficient": cadence.get("recent_profile_sufficient"),
        "baseline_source": cadence.get("baseline_source"),
        "baseline_window_days": cadence.get("baseline_window_days", params.get("history_days")),
        "baseline_start": cadence.get("baseline_start"),
        "baseline_end": cadence.get("baseline_end"),
        "baseline_reason": cadence.get("baseline_reason"),
        "baseline_active_days": cadence.get("active_days"),
        "baseline_span_days": cadence.get("span_days"),
        "baseline_active_months": cadence.get("active_months"),
        "baseline_gap_samples": cadence.get("baseline_gap_samples"),
        "baseline_completed_gaps_days": cadence.get("baseline_completed_gaps_days"),
        "personal_absence_threshold_days": cadence.get("absence_threshold"),
    }


def _history_html(details):
    if not details:
        return ""
    requirements = details["history_requirements"]
    measures = (
        ("Giorni distinti con commit", "history_active_days", "min_active_days"),
        ("Durata fra primo e ultimo giorno attivo", "history_span_days", "min_span_days"),
        ("Mesi di calendario con commit", "history_active_months", "min_active_months"),
    )
    history_values = "".join(
        f'<div><dt>{caption}</dt><dd>{_esc(_fmt(details.get(key)))} osservati / '
        f'{_esc(_fmt(requirements.get(minimum)))} richiesti</dd></div>'
        for caption, key, minimum in measures)
    source = details.get("baseline_source")
    source_label = (f"Finestra recente di {_fmt(details.get('baseline_window_days'))} giorni prima dell’ultimo commit"
                    if source == "recent365" else "Storia completa osservata" if source == "fullhistory"
                    else _fmt(source))
    period = f"{_date_label(details.get('baseline_start'))} – {_date_label(details.get('baseline_end'))}"
    reason = details.get("history_eligible_reason") or "Esamina i requisiti della storia e i valori osservati."
    baseline_reason = details.get("baseline_reason") or ""
    threshold = details.get("personal_absence_threshold_days")
    threshold_note = (f'<p>Soglia personale di assenza: <strong>{_esc(_fmt(threshold))} giorni</strong>.</p>'
                      if threshold is not None else '<p>Soglia personale di assenza non stimata: storia insufficiente.</p>'
                      if details.get("history_eligible") is False else '<p>Soglia personale di assenza non disponibile.</p>')
    return f'''<details class="history-profile"><summary>Storia personale e periodo di riferimento</summary>
<p><strong>Storia completa sufficiente:</strong> {_esc(_fmt(details.get("history_eligible")))}. {_esc(reason)}</p>
<dl class="metrics">{history_values}</dl>
<p><strong>Periodo per stimare la frequenza abituale:</strong> {_esc(source_label)}.<br>{_esc(period)}</p>
<p>{_esc(baseline_reason)}</p><dl class="metrics">
<div><dt>Giorni attivi nel periodo di riferimento</dt><dd>{_esc(_fmt(details.get("baseline_active_days")))}</dd></div>
<div><dt>Durata del periodo (giorni)</dt><dd>{_esc(_fmt(details.get("baseline_span_days")))}</dd></div>
<div><dt>Mesi attivi nel periodo</dt><dd>{_esc(_fmt(details.get("baseline_active_months")))}</dd></div>
<div><dt>Pause storiche completate incluse</dt><dd>{_esc(_fmt(details.get("baseline_gap_samples")))}</dd></div>
</dl>{threshold_note}<p class="footnote">La storia sufficiente permette di valutare la frequenza personale;
ogni euristica richiede anche i propri dati. Le pause seguite da un ritorno restano nel periodo selezionato.
La pausa corrente fino alla data di osservazione non entra nella stima della frequenza.</p></details>'''


def _history_method_notice(rows, temporal_data, params):
    profiles = [history_details(row, temporal_data, params) for row in rows]
    profiles = [profile for profile in profiles if profile]
    if not profiles:
        return ""
    requirements = profiles[0]["history_requirements"]
    sufficient = sum(profile.get("history_eligible") is True for profile in profiles)
    recent_days = profiles[0].get("baseline_window_days")
    subject = "autore" if sufficient == 1 else "autori"
    verb = "ha" if sufficient == 1 else "hanno"
    return f'''<details class="notice history-method"><summary>Come viene valutata la storia personale?</summary><p>
Si considera la storia completa osservata: almeno {_esc(_fmt(requirements.get("min_active_days")))} giorni distinti
con commit, una durata di almeno {_esc(_fmt(requirements.get("min_span_days")))} giorni e attività in almeno
{_esc(_fmt(requirements.get("min_active_months")))} mesi di calendario. {sufficient} {subject} su {len(profiles)}
{verb} storia sufficiente; gli altri controlli preliminari restano necessari.</p>
<p>Per stimare la frequenza abituale si preferisce la finestra di {_esc(_fmt(recent_days))} giorni prima
dell’ultimo commit, se contiene abbastanza dati; altrimenti si usa la storia completa. Questa scelta conserva
anche gli autori che hanno rallentato dopo un periodo di partecipazione più consistente.
Le pause storiche seguite da un ritorno sono comprese nel periodo selezionato; la pausa corrente è esclusa.
H1, H2 e gli altri criteri restano non valutabili quando mancano i loro specifici requisiti.</p></details>'''


def render_report(output, data, results, messages, model_meta, params, temporal_data=None, social_data=None):
    """Write report.html without external assets, hidden remote calls, or raw JSON scripts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(results, dict):
        entries = results.get("results", results.get("authors", []))
        rows = [dict(value, actor=value.get("actor", key)) for key, value in entries.items()] if isinstance(entries, dict) else list(entries)
    else:
        rows = list(results)
    rows.sort(key=lambda r: ({"abbandono": 0, "rischio": 1, "altri": 2, "non-valutabile": 3}[_group(r)],
                             -(_number(r.get("heuristic_active_count")) or 0), str(r.get("login", ""))))
    counts = Counter(_group(row) for row in rows)
    provisional_count = sum(observed_provisional(row) for row in rows)
    meta = data.get("meta", {})
    cutoff = meta.get("observed_until", meta.get("cutoff"))
    repository = meta.get("repository", "Repository")
    complete = meta.get("complete_in_declared_scope") is True
    actors = data.get("actors", {})
    cards = []
    for index, row in enumerate(rows):
        actor_id = row.get("actor", row.get("id", ""))
        actor = actors.get(actor_id, {})
        login = row.get("login") or actor.get("login") or actor_id or "Autore non identificato"
        author_names = row.get("author_names", actor.get("author_names", actor.get("names", []))) or []
        if isinstance(author_names, str):
            author_names = [author_names]
        display_name = row.get("name") or actor.get("name") or actor.get("author_name") or (author_names[0] if author_names else login)
        category = str(row.get("classification", row.get("category", "non_valutabile")))
        category_name = CATEGORY_NAMES.get(category, category.replace("_", " ").capitalize())
        group = _group(row)
        provisional = observed_provisional(row)
        criteria = _criteria(row, actor_id, temporal_data, social_data)
        robust_criteria = {str(key).upper(): value for key, value in row.get("robust_heuristics", {}).items()}
        available = sum(value.get("available") is True for key, value in criteria.items() if key in HEURISTIC_NAMES)
        triggered = sum(value.get("available") is True and value.get("triggered") is True
                        for key, value in criteria.items() if key in HEURISTIC_NAMES)
        uncertain = row.get("review_data_uncertain") is True or category == "non_valutabile_review_mancanti"
        score_text = 'Da verificare' if group in ('abbandono', 'rischio') else 'Non valutabile' if group == 'non-valutabile' else 'Esito descrittivo'
        score_label = 'Valutazione sui dati osservati' if provisional else 'Valutazione qualitativa'
        explanation = ('La categoria deriva dalla combinazione delle regole, non dal conteggio degli indicatori. '
                       'I conteggi mostrano soltanto quanti criteri sono disponibili e attivati. Non è stimata una probabilità di abbandono.')
        reasons = row.get("reasons") or []
        if isinstance(reasons, str):
            reasons = [reasons]
        reason_html = "".join(f"<li>{_esc(reason)}</li>" for reason in reasons)
        quality_html = ""
        robustness_html = ""
        provisional_badge = ('<span class="provisional-badge">Valutazione provvisoria — dati incompleti</span>'
                             if provisional else "")
        if uncertain or row.get("review_evidence_incomplete") is True:
            observed = str(row.get("observed_classification", category))
            observed_name = CATEGORY_NAMES.get(observed, observed.replace("_", " ").capitalize())
            quality_note = row.get("data_quality_note") or (
                "Questo esito usa le attività, le review e i testi recuperati. Le review mancanti possono modificarlo."
                if provisional else "Le review mancanti possono modificare questo esito; la valutazione finale è sospesa."
                if uncertain else "Alcuni criteri sono non valutabili per review mancanti; la categoria finale rimane determinabile.")
            pr_numbers = row.get("missing_review_prs") or []
            missing_note = (f'<p>PR rilevanti con review non recuperabili: {_esc(_fmt(pr_numbers))}.</p>'
                            if pr_numbers else "")
            observed_note = (f'<p><strong>Segnale sui dati osservati — provvisorio:</strong> {_esc(observed_name)}</p>'
                             if uncertain and not provisional else "")
            quality_html = (f'<div class="notice author-quality"><p><strong>Qualità dei dati:</strong> {_esc(quality_note)}</p>'
                            f'{observed_note}{missing_note}</div>')
        if provisional:
            robust_category = str(row.get("robust_classification", "non_valutabile_review_mancanti"))
            robust_name = CATEGORY_NAMES.get(robust_category, robust_category.replace("_", " ").capitalize())
            robust_reasons = row.get("robust_reasons") or []
            if isinstance(robust_reasons, str):
                robust_reasons = [robust_reasons]
            affected = [code for code in HEURISTIC_NAMES if isinstance(robust_criteria.get(code), dict)
                        and robust_criteria[code].get("available") is False
                        and criteria.get(code, {}).get("available") is True]
            reason_list = ''.join(f'<li>{_esc(reason)}</li>' for reason in robust_reasons)
            affected_note = (f'<p>Criteri valutabili sui dati osservati, ma sensibili alle lacune: '
                             f'{_esc(", ".join(affected))}.</p>' if affected else "")
            robustness_html = f'''<details class="robustness"><summary>Che cosa le lacune potrebbero cambiare</summary>
<p><strong>Valutazione conservativa:</strong> {_esc(robust_name)}.</p>
<p>L’esito principale descrive il materiale recuperato. Le review ignote potrebbero contenere un’attività
più recente, un testo diverso o una risposta: l’esito non viene garantito rispetto ai dati mancanti.</p>
{affected_note}{('<ul>' + reason_list + '</ul>') if reason_list else ''}
<p class="footnote">Il numero e gli autori delle review mancanti restano sconosciuti; non vengono stimati
come zero né sostituiti da sentiment neutro.</p></details>'''
        evidence_html = []
        for evidence in row.get("evidence", [])[:12]:
            stamp = evidence.get("at") or evidence.get("id", "Messaggio")
            score_negative = _number(evidence.get("p_negative"))
            score_note = f" · punteggio negativo del testo: {_fmt(score_negative * 100)}%" if score_negative is not None else ""
            evidence_html.append(f'<li><div>{_link(evidence.get("url"), _date_label(stamp))}{_esc(score_note)}</div>'
                                 f'<blockquote>{_esc(evidence.get("excerpt", evidence.get("text", "")))}</blockquote></li>')
        identity_hint = " · ".join(dict.fromkeys(str(name) for name in author_names if str(name) != str(display_name)))
        raw_login = str(login)
        profile_url = f"https://github.com/{raw_login}" if raw_login and all(c.isalnum() or c == "-" for c in raw_login) else None
        identity_label = '@' + raw_login if profile_url else 'Account GitHub non associato'
        if group == 'non-valutabile' and category != 'non_valutabile_review_mancanti':
            history = history_details(row, temporal_data, params)
            req = history.get('history_requirements') or {}
            history_note = (f"Storia osservata: {_fmt(history.get('history_active_days'))} giorni con commit "
                            f"(minimo {_fmt(req.get('min_active_days'))}), {_fmt(history.get('history_span_days'))} giorni di durata "
                            f"(minimo {_fmt(req.get('min_span_days'))}), {_fmt(history.get('history_active_months'))} mesi attivi "
                            f"(minimo {_fmt(req.get('min_active_months'))})." if history else '')
            cards.append(f'''<article class="author-card non-valutabile" data-group="non-valutabile" data-assessment="ordinario"
data-search="{_esc(' '.join([str(display_name), raw_login, identity_hint, category_name]).casefold())}">
<span class="status non-valutabile">{_esc(category_name)}</span><h3>{_esc(display_name)}</h3>
<p class="identity">{_link(profile_url, identity_label)}</p>{quality_html}<p>{_esc(history_note)}</p>
{('<ul class="reasons">' + reason_html + '</ul>') if reason_html else ''}
<details><summary>Perché non c’è una valutazione finale?</summary><p>{_esc(history.get('history_eligible_reason') or category_name)}</p>
<p>I requisiti preliminari non sono soddisfatti. Questo non significa assenza di rischio.
I valori diagnostici, se presenti, restano consultabili nei risultati JSON e nel CSV.</p></details></article>''')
            continue
        cards.append(f'''<article class="author-card {group}" data-group="{group}" data-assessment="{'provvisorio' if provisional else 'ordinario'}" data-search="{_esc(' '.join([str(display_name), raw_login, identity_hint, category_name]).casefold())}">
<div class="author-top"><div><span class="status {group}">{_esc(category_name)}</span>
{provisional_badge}
<h3>{_esc(display_name)}</h3><p class="identity">{_link(profile_url, identity_label)}{(' · ' + _esc(identity_hint)) if identity_hint else ''}</p></div>
<div class="score"><strong>{score_text}</strong><span>{score_label}</span><small>{triggered} attivate / {available} valutabili · {7 - available} non valutabili</small></div></div>
{quality_html}
<p class="score-explanation">{_esc(explanation)}</p>
{robustness_html}
<div class="author-stats"><div><strong>{_esc(_fmt(row.get('commits')))}</strong><span>commit osservati</span></div>
<div><strong>{_esc(_fmt(row.get('commit_gap_days')))}</strong><span>giorni senza commit</span></div>
<div><strong>{_esc(_fmt(row.get('all_activity_gap_days')))}</strong><span>giorni dall’ultima attività osservata</span></div>
<div><strong>{_esc(_date_label(row.get('last_activity')))}</strong><span>ultima attività osservata</span></div></div>
{_history_html(history_details(row, temporal_data, params))}
{('<ul class="reasons">' + reason_html + '</ul>') if reason_html else ''}
{_activity_html(row, temporal_data, params)}
<details class="author-details"><summary>Esamina le 7 euristiche e i messaggi</summary>
{_social_reference_html(row)}<div class="criteria">
{''.join(_criterion_html(code, criteria.get(code, {}), robust_criteria.get(code), provisional) for code in HEURISTIC_NAMES)}</div>
<h4>Messaggi a supporto</h4>{('<ol class="evidence">' + ''.join(evidence_html) + '</ol>') if evidence_html else '<p>Nessun estratto disponibile. Questo non implica un sentiment neutro.</p>'}
<p class="footnote">Leggi il contesto completo prima di annotare il caso. I segnali osservati non stabiliscono la motivazione personale dell’autore.</p></details></article>''')
    message_counts = Counter(str(message.get("sentiment_status", "non_analizzato")) for message in messages)
    scored_count = message_counts.get("ok", 0)
    model_name = next((model_meta.get(key) for key in ("model_id", "backend", "model", "name", "method")
                       if model_meta.get(key)), "Modello non specificato") if isinstance(model_meta, dict) else "Modello non specificato"
    model_details = _esc(json.dumps(model_meta or {}, ensure_ascii=False, indent=2, sort_keys=True))
    execution_html = ''
    if isinstance(model_meta, dict) and model_meta.get('device'):
        target_device = model_meta.get('device_name', model_meta['device'])
        execution_html = (f'<p><strong>Dispositivo del sentiment:</strong> {_esc(target_device)} '
                          f'({_esc(model_meta["device"])}), lotti da {_esc(_fmt(model_meta.get("batch_size")))} testi.</p>')
        sources = model_meta.get('inference_sources', {})
        devices = sorted({str(source.get('device', 'ignoto')) for source in sources.values()})
        if len(devices) > 1:
            execution_html += ('<p>Questa analisi riutilizza risultati ottenuti con più dispositivi: '
                               + _esc(', '.join(devices)) + '. I punteggi già salvati sono conservati; '
                               'la provenienza di ciascun risultato è registrata nei dati del sentiment. '
                               'Piccole differenze numeriche fra CPU e GPU sono possibili.</p>')
    parameters = _esc(json.dumps(params or {}, ensure_ascii=False, indent=2, sort_keys=True))
    downloads = " ".join(f'<a class="download" href="{name}">{label}</a>' for name, label in
                         (("07_risultati.json", "Risultati JSON"), ("autori.csv", "Sviluppatori CSV"),
                          ("revisione_manuale.csv", "Scheda revisione manuale"), ("manifest.json", "Manifesto della ricerca"),
                          ("comparison.json", "Confronto con proxy del paper")) if (output / name).is_file())
    review_gaps = meta.get("review_gaps") or []
    coverage = ("Completa nel perimetro dichiarato" if complete and not review_gaps else
                "Incompleta: review non recuperabili; esiti osservati con incertezza dichiarata" if review_gaps else
                "Incompleta: esiti da non interpretare come conclusivi")
    coverage_class = "complete" if complete and not review_gaps else "incomplete"
    privacy = "Repository privato · dati conservati localmente" if meta.get("private") or meta.get("repository_private") else "Report locale · nessun caricamento esterno"
    synthetic_notice = ('<div class="notice"><p><strong>DATI SINTETICI DI VERIFICA — NON SONO RISULTATI DELLA TESI.</strong> '
                        'Autori, messaggi e attività in questa pagina sono dati artificiali usati per collaudare il programma.</p></div>'
                        if meta.get("synthetic") else "")
    default_filter = ("valutati" if provisional_count else
                      "segnalati" if counts["abbandono"] + counts["rischio"] else "tutti")
    page = '''<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><title>Osservatorio rage quitting · __REPOSITORY__</title>
<style>
:root{color-scheme:light;--ink:#142b3b;--muted:#526574;--line:#dbe4e7;--teal:#087e82;--cream:#f4f6f5;--red:#a32e2e;--gold:#95600c}*{box-sizing:border-box}body{margin:0;background:var(--cream);color:var(--ink);font:15px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}a{color:#046c76;text-underline-offset:3px}button,input,select{font:inherit}header{background:#102e3d;color:#fff;padding:48px max(24px,calc((100vw - 1200px)/2)) 44px}.eyebrow{text-transform:uppercase;font-size:12px;letter-spacing:.14em;color:#83dcda}h1{font-size:clamp(29px,4vw,44px);line-height:1.2;letter-spacing:-.03em;margin:10px 0 14px}header p{color:#d5e4e9;margin:7px 0}.repo{font-size:21px;font-weight:600}.shell{max-width:1248px;padding:28px 24px 60px;margin:auto}.notice{border:1px solid #d7e4e7;border-left:4px solid var(--teal);border-radius:8px;background:#fff;padding:18px 22px;margin:0 0 24px}.notice p{margin:4px 0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:28px}.stat{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px 20px}.stat strong{display:block;font-size:32px;line-height:1.3}.stat span{font-size:13px;color:var(--muted)}.stat.red strong{color:var(--red)}.stat.gold strong{color:var(--gold)}h2{font-size:24px;margin:0 0 7px}.section-intro{color:var(--muted);margin:0 0 18px}.toolbar{display:flex;gap:12px;align-items:end;flex-wrap:wrap;margin:0 0 12px}.toolbar label{display:grid;gap:5px;font-size:13px;font-weight:600}.search{flex:1;min-width:200px}input,select{padding:11px 12px;border:1px solid #bccdd2;border-radius:7px;background:#fff;color:var(--ink)}input:focus,select:focus,summary:focus-visible,a:focus-visible{outline:3px solid #71c4c3;outline-offset:2px}.visible-count{font-size:13px;color:var(--muted);margin:0 0 18px}.author-card{background:white;border:1px solid var(--line);border-radius:13px;margin-bottom:17px;padding:24px}.author-card.abbandono{border-left:4px solid #b84848}.author-card.rischio{border-left:4px solid #be8731}.author-top{display:flex;gap:24px;justify-content:space-between;align-items:flex-start}h3{font-size:23px;line-height:1.3;margin:10px 0 4px;overflow-wrap:anywhere}.identity{color:var(--muted);margin:0;overflow-wrap:anywhere}.status{display:inline-block;border-radius:5px;font-size:12px;padding:3px 8px;background:#eef3f5;color:#3d5664}.status.abbandono{background:#fce8e7;color:#8b2626}.status.rischio{background:#fff0d6;color:#845209}.score{min-width:210px;text-align:right;display:flex;flex-direction:column}.score strong{font-size:34px;letter-spacing:-.04em;line-height:1.2;color:var(--teal)}.score span{font-size:12px;font-weight:650}.score small{font-size:11px;color:var(--muted)}.score-explanation{font-size:12px;color:var(--muted);padding:10px 0 0;margin:6px 0 18px}.author-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;border-top:1px solid #ebeff1;border-bottom:1px solid #ebeff1;padding:16px 0}.author-stats strong{display:block;font-size:16px;font-variant-numeric:tabular-nums}.author-stats span{font-size:12px;color:var(--muted)}.reasons{padding-left:20px;font-size:14px;margin-bottom:18px}.author-details>summary{font-weight:650;color:#066e76;padding:14px 0 0;cursor:pointer}.criteria{margin-top:18px;display:grid;gap:8px}.criterion{border:1px solid var(--line);border-radius:7px;padding:0 12px}.criterion>summary{padding:10px 0;display:flex;align-items:center;gap:10px;cursor:pointer;font-size:13px}.criterion-code{font-size:11px;font-weight:700;color:#4d6271}.criterion-state{margin-left:auto;white-space:nowrap;font-size:11px;font-weight:650;border-radius:4px;padding:2px 6px;background:#edf4f4;color:#277170}.criterion.on .criterion-state{background:#fff0d6;color:#845209}.criterion.na .criterion-state{background:#edf0f3;color:#637481}.criterion p{font-size:13px}.metrics{font-size:12px}.metrics div{display:grid;grid-template-columns:minmax(180px,1fr) 1fr;border-top:1px solid #edf1f3;padding:5px 0;gap:12px}.metrics dt{color:var(--muted)}.metrics dd{margin:0;overflow-wrap:anywhere}.evidence{padding-left:20px;font-size:13px}.evidence li{margin:15px 0}blockquote{margin:6px 0;background:#f4f7f8;border-left:3px solid #b6d5d8;padding:12px 15px;white-space:pre-wrap;overflow-wrap:anywhere}.footnote{font-size:12px;color:var(--muted)}.method{margin-top:36px;padding-top:25px;border-top:1px solid #cad8dd}.method details{margin:16px 0}.method summary{cursor:pointer;font-weight:600}pre{font:12px/1.7 ui-monospace,monospace;background:#eaf0f1;padding:16px;overflow:auto;border-radius:6px;white-space:pre-wrap;overflow-wrap:anywhere}.download{display:inline-block;font-size:13px;background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:4px 5px 4px 0}.coverage{display:inline-block;font-size:12px;padding:3px 8px;border-radius:4px;margin-top:7px}.coverage.complete{background:#dff2ec;color:#17644f}.coverage.incomplete{background:#ffe9c5;color:#734801}[hidden]{display:none!important}#empty{padding:30px;text-align:center;border:1px dashed #b8cacf;color:var(--muted);border-radius:9px}footer{font-size:12px;margin-top:30px;color:var(--muted)}@media(max-width:760px){header{padding:30px 20px}.shell{padding:20px 14px 40px}.stats{grid-template-columns:repeat(2,1fr);gap:9px}.stat{padding:14px}.author-card{padding:18px}.author-top{flex-direction:column;gap:14px}.score{text-align:left;min-width:0}.author-stats{grid-template-columns:repeat(2,1fr)}.criterion>summary{flex-wrap:wrap}.criterion-state{margin-left:0}.metrics div{grid-template-columns:1fr 1fr}}@media print{header{background:white;color:#142b3b;padding:20px}header p,.eyebrow{color:#526574}.toolbar,.visible-count{display:none}.shell{padding:0}.author-card{break-inside:avoid}.author-card[hidden]{display:block!important}.score strong{color:#142b3b}a{color:inherit}.stats{grid-template-columns:repeat(4,1fr)}}
.history-profile{margin-top:16px}.history-profile>summary{cursor:pointer;font-weight:650;color:#066e76}.history-profile p{font-size:13px}
.provisional-badge{display:block;width:fit-content;font-size:12px;font-weight:650;background:#fff0d6;color:#754b08;border:1px solid #e8cf9f;border-radius:5px;padding:3px 8px;margin-top:8px}.robustness{border:1px solid #e5d2ad;border-radius:7px;padding:10px 14px;margin-bottom:18px}.robustness>summary{cursor:pointer;font-weight:650;color:#754b08}.robustness p,.robustness li{font-size:13px}.criterion-uncertainty{background:#fff6e6;padding:9px 12px;border-radius:5px}.assessment-summary{font-size:13px;color:var(--muted);margin:-12px 0 24px}
.score strong{font-size:21px;letter-spacing:0}.notice>summary{cursor:pointer;font-weight:700}.notice[open]>summary{margin-bottom:12px}.legend-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}.legend-grid p{font-size:13px}.activity-check{background:#f2f8f8;border:1px solid #c6dede;border-radius:8px;padding:16px 18px;margin-top:18px}.activity-check h4,.social-reference h4{margin:0 0 8px}.activity-check p,.social-reference p{font-size:13px}.technical{margin-bottom:12px}.technical summary{cursor:pointer;font-size:12px;color:var(--muted)}.social-reference{padding:16px 0;border-bottom:1px solid var(--line);margin-bottom:15px}@media(max-width:760px){.legend-grid{grid-template-columns:1fr;gap:10px}}
</style></head><body><header><div class="eyebrow">Studio di tesi · Analisi osservazionale</div><h1>Segnali di disimpegno nel progetto</h1>
<p class="repo">__REPOSITORY__</p><p>Osservazione fino al __CUTOFF__ · __PRIVACY__</p><span class="coverage __COVERAGE_CLASS__">__COVERAGE__</span></header>
<main class="shell">__SYNTHETIC_NOTICE__
__REVIEW_GAP_NOTICE__<details class="notice"><summary>Chi viene segnalato e perché?</summary>
<p>Si controllano prima identità, qualità della raccolta, vitalità del progetto e storia personale sufficiente.
Un possibile abbandono con segnali negativi richiede assenza oltre la soglia personale sia nei commit sia nelle altre attività,
insieme a H3 o H4 attivata vicino all’ultima attività. H1 e H2 non sono necessari per questa combinazione.</p>
<p>Per il rischio precoce servono un’anomalia H1 o H2 e un deterioramento H4 vicino al presente, dopo i controlli preliminari.
H5–H7 aggiungono contesto sociale. Per gli inattivi guardano il periodo prima dell’ultima attività;
per gli attivi guardano il periodo recente alla fine della raccolta.</p>
<p>Le categorie sono indicazioni da verificare manualmente. <strong>Non viene stimata una probabilità di abbandono.</strong>
Il sentiment del testo non dimostra rabbia o motivazioni personali; neppure una lunga inattività prova un abbandono definitivo.</p></details>
__HISTORY_METHOD_NOTICE__
<section class="notice legend" aria-label="Legenda dei criteri"><strong>Come leggere le euristiche</strong>
<div class="legend-grid"><p><b>Attivata</b><br>I dati soddisfano la regola. È un indizio da interpretare.</p>
<p><b>Non attivata</b><br>I dati permettono il controllo, ma la regola non è soddisfatta. Non esclude un abbandono.</p>
<p><b>Non valutabile</b><br>Mancano dati utilizzabili o requisiti minimi. Non vale come esito negativo.</p></div>
<p class="footnote">“Provvisorio” indica che review mancanti potrebbero cambiare l’esito. L’inattività è mostrata separatamente dalle 7 euristiche.</p></section>
<div class="stats"><div class="stat red"><strong>__EXIT_COUNT__</strong><span>Possibili abbandoni da verificare</span></div><div class="stat gold"><strong>__RISK_COUNT__</strong><span>Segnali di rischio da verificare</span></div><div class="stat"><strong>__NA_COUNT__</strong><span>Autori non valutabili / esclusi</span></div><div class="stat"><strong>__TOTAL_COUNT__</strong><span>Autori nel report</span></div></div>
<p class="assessment-summary"><strong>__PROVISIONAL_COUNT__ esiti provvisori per dati incompleti.</strong> Sono inclusi nelle rispettive categorie, senza essere conteggiati come esclusioni per le sole review mancanti. Gli esiti sono categorie descrittive, non probabilità.</p>
<h2>Sviluppatori e motivazioni</h2><p class="section-intro">Confronta esito, copertura e singoli criteri. Ordine: categoria, numero di criteri attivati, account. Più criteri attivati non significano automaticamente una maggiore probabilità di abbandono.</p>
<div class="toolbar"><label class="search" for="search">Cerca autore o account<input id="search" type="search" placeholder="Nome, account GitHub o categoria" autocomplete="off"></label>
<label for="filter">Mostra<select id="filter" data-default="__DEFAULT_FILTER__"><option value="valutati">Autori valutati</option><option value="segnalati">Solo casi da verificare</option><option value="abbandono">Possibili abbandoni</option><option value="rischio">Segnali di rischio</option><option value="altri">Altri autori valutabili</option><option value="provvisori">Esiti provvisori per dati incompleti</option><option value="non-valutabile">Non valutabili / esclusi</option><option value="tutti">Tutti gli autori</option></select></label></div>
<p id="visible-count" class="visible-count" aria-live="polite"></p><div id="cards">__CARDS__</div><p id="empty" hidden>Nessun autore corrisponde ai filtri. Seleziona “Tutti gli autori” per consultare l’intera coorte.</p>
<section class="method"><h2>Perimetro e riproducibilità</h2><p><strong>Testi analizzati:</strong> __SCORED_COUNT__ su __MESSAGES_COUNT__ messaggi raccolti. I testi non valutabili non sono trattati come neutri.</p>
<p><strong>Modello del sentiment:</strong> __MODEL_NAME__. Il punteggio negativo riguarda la classificazione del testo; la soglia __H3_THRESHOLD__ su 1 in H3 è un parametro del metodo, non una probabilità di abbandono.</p>
__EXECUTION_DETAILS__
<p>Le euristiche sociali H5–H7 sono proxy operativi degli appunti, non implementazioni validate dei community smells del paper. Le finestre sono ancorate all’ultima attività osservata degli inattivi con storia sufficiente, oppure alla fine della raccolta negli altri casi. Le date sono esplicite per autore; questa ricostruzione non dimostra causalità. Un ritardo di risposta o una PR chiusa senza merge non dimostrano frustrazione.</p>
<p>Il perimetro GitHub comprende la cronologia Git raccolta, issue, pull request, commenti e review. Restano esclusi i canali esterni, le Discussions, le reazioni, le richieste di review non rappresentate da una review inviata, i commenti sui commit e i dati eliminati. La cronologia osservata oggi non ricostruisce perfettamente ciò che era visibile in passato.</p>
<p>__DOWNLOADS__</p><details><summary>Parametri usati nell’analisi</summary><pre>__PARAMETERS__</pre></details><details><summary>Modello e valutazione del sentiment</summary><pre>__MODEL_DETAILS__</pre></details>
</section><footer>Pagina autonoma: funziona senza connessione. I collegamenti alle evidenze aprono GitHub solo quando vengono selezionati; per repository privati servono i normali permessi dell’account. Il report può contenere nomi e testi del repository: conservalo nel perimetro autorizzato.</footer></main>
<script>
(()=>{'use strict';const input=document.getElementById('search'),filter=document.getElementById('filter'),cards=Array.from(document.querySelectorAll('.author-card')),count=document.getElementById('visible-count'),empty=document.getElementById('empty');filter.value=filter.dataset.default;function update(){const query=input.value.toLocaleLowerCase('it').trim(),selected=filter.value;let n=0;for(const card of cards){const group=card.dataset.group;const match=selected==='tutti'||selected===group||(selected==='valutati'&&group!=='non-valutabile')||(selected==='segnalati'&&(group==='abbandono'||group==='rischio'))||(selected==='provvisori'&&card.dataset.assessment==='provvisorio');card.hidden=!(match&&card.dataset.search.toLocaleLowerCase('it').includes(query));if(!card.hidden)n++;}count.textContent=n+' autori visualizzati su '+cards.length;empty.hidden=n!==0;}input.addEventListener('input',update);filter.addEventListener('change',update);update();})();
</script></body></html>'''
    substitutions = {
        "REPOSITORY": _esc(repository), "CUTOFF": _esc(_date_label(cutoff)), "PRIVACY": _esc(privacy),
        "COVERAGE": _esc(coverage), "COVERAGE_CLASS": coverage_class, "EXIT_COUNT": str(counts["abbandono"]),
        "RISK_COUNT": str(counts["rischio"]), "NA_COUNT": str(counts["non-valutabile"]), "TOTAL_COUNT": str(len(rows)),
        "PROVISIONAL_COUNT": str(provisional_count),
        "DEFAULT_FILTER": default_filter, "CARDS": "".join(cards), "SCORED_COUNT": str(scored_count),
        "MESSAGES_COUNT": str(len(messages)), "MODEL_NAME": _esc(_fmt(model_name)), "DOWNLOADS": downloads,
        "PARAMETERS": parameters, "MODEL_DETAILS": model_details,
        "H3_THRESHOLD": _esc(_fmt(params.get('final_negative_threshold', .15), 3)),
        "EXECUTION_DETAILS": execution_html,
        "SYNTHETIC_NOTICE": synthetic_notice,
        "REVIEW_GAP_NOTICE": _review_gap_notice(meta, provisional_count > 0),
        "HISTORY_METHOD_NOTICE": _history_method_notice(rows, temporal_data, params),
    }
   
    import re
    page = re.sub(r"__([A-Z_]+)__", lambda match: substitutions.get(match.group(1), match.group(0)), page)
    path = output / "report.html"
    path.write_text(page, encoding="utf-8")
    return path

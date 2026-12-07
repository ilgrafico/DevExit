
from datetime import datetime


def number(value):
    if value is None:
        return 'non disponibile'
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return f'{value:.2f}'.rstrip('0').rstrip('.').replace('.', ',')
    return str(value)


def date(value):
    if not value:
        return 'non disponibile'
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).strftime('%d/%m/%Y')
    except (ValueError, AttributeError):
        return str(value)


def explain_criterion(code, criterion):
    """Return (purpose, observations, limits), escaped only by the HTML renderer."""
    m = criterion.get('metrics', {})
    n = lambda key: number(m.get(key))
    if code == 'H1':
        return (
            'Confronta la pausa corrente dei commit con le pause storiche dello stesso mese dell’anno. '
            'Serve a distinguere un’assenza insolita da una pausa compatibile con le abitudini stagionali.',
            f"Anni comparabili: {len(m.get('comparable_years') or [])}, minimo {n('minimum_years')}. "
            f"Pause storiche complete: {n('completed_gap_samples')}, minimo {n('minimum_gaps')}. "
            f"Pausa corrente: {n('current_commit_gap_days')} giorni. Soglia stagionale: {n('absence_threshold_days')} giorni, "
            f"ottenuta dal massimo storico più {n('std_multiplier')} volte la deviazione standard.",
            'H1 guarda la pausa alla data finale dell’osservazione. Se mancano anni o pause comparabili, '
            'non può dare un esito. Il controllo della soglia personale di inattività resta distinto da H1.')
    if code == 'H2':
        return (
            'Cerca un calo dei commit nelle due finestre consecutive alla data finale dell’osservazione, '
            'verificando che non sia spiegato dalla stagionalità.',
            f"Commit nella finestra precedente: {n('previous_commits')}; nella più recente: {n('recent_commits')}. "
            f"Servono almeno {n('minimum_prior_commits')} commit precedenti. Il calo deve raggiungere "
            f"la frazione {n('drop_threshold')} sia prima sia dopo la correzione stagionale; "
            f"calo corretto osservato: {n('seasonally_adjusted_drop_fraction')}.",
            'Due finestre entrambe vuote non dimostrano un nuovo rallentamento: il rapporto non è stimabile. '
            'Un autore assente da anni può comunque essere riconosciuto dal controllo di inattività.')
    if code == 'H3':
        label = {'neutral': 'neutro', 'negative': 'negativo', 'positive': 'positivo'}.get(m.get('predicted_label'), m.get('predicted_label') or 'non disponibile')
        return (
            'Esamina l’ultimo messaggio osservato dell’autore in una pull request. Se quel testo non è analizzabile, '
            'non viene sostituito da un messaggio precedente più favorevole alla regola.',
            f"Messaggio del {date(m.get('message_at'))}. Punteggio negativo del testo: {n('p_negative')} su 1; "
            f"H3 si attiva se è strettamente maggiore di {n('threshold')}. Classe prevalente del modello: {label}. "
            f"Distanza dalla data di riferimento: {n('age_at_anchor_days')} giorni.",
            'Un punteggio negativo sopra la soglia può coesistere con una classe prevalente neutra. '
            'Il modello classifica il testo: non misura la rabbia né la probabilità di abbandono della persona. '
            'Per contribuire alla segnalazione, il testo deve anche essere vicino all’ultima attività (o al presente per gli attivi).')
    if code == 'H4':
        means = m.get('negative_means') or []
        threshold = m.get('negative_threshold')
        first_limit = number(1 - threshold) if isinstance(threshold, (int, float)) else 'non disponibile'
        return (
            'Cerca un deterioramento progressivo del sentiment, non soltanto un singolo messaggio negativo. '
            'Le medie mobili mantengono l’ordine dei testi e non saltano quelli non valutabili.',
            f"Messaggi disponibili: {n('messages')} su {n('required_messages')} richiesti negli ultimi {n('max_age_days')} giorni "
            f"rispetto al riferimento. Medie su {n('rolling_window')} messaggi. "
            f"Prima media: {number(means[0] if means else None)}; ultima: {number(means[-1] if means else None)}. "
            f"Aumento: {n('delta')}, minimo {n('delta_threshold')}. La prima media deve essere ≤ {first_limit}, "
            f"tutte le medie devono essere non decrescenti e le ultime {n('stable_windows_required')} "
            f"devono essere ≥ {n('negative_threshold')}.",
            'Tutte queste condizioni devono valere insieme. Un aumento isolato non basta; anche la finestra finale '
            'deve essere vicina alla data di riferimento per contribuire alla segnalazione.')
    period = f"Periodo: dal {date(m.get('window_start'))} al {date(m.get('window_end'))} (inizio escluso, fine inclusa). "
    if code == 'H5':
        return (
            'Cerca poca comunicazione sulle PR durante un periodo in cui l’autore continua a produrre commit. '
            'L’assenza simultanea di commit e messaggi non basta per parlare di isolamento.',
            period + f"Commit: {n('recent_commits')}, minimo {n('min_commits')}. Comunicazioni in uscita: "
            f"{n('outgoing_pr_communications')}; soglia di poche comunicazioni: al massimo {n('max_outgoing')}. "
            f"PR mature recenti: {n('mature_recent_prs')}, di cui {n('unresponded_recent_prs')} senza risposta umana esterna. "
            f"Con attività tecnica sufficiente, basta il ramo poche comunicazioni oppure almeno {n('min_prs')} PR mature "
            f"con quota senza risposta ≥ {n('unresponded_threshold')}.",
            'Conta aperture, commenti e review nelle PR; non osserva tutti i canali di comunicazione. '
            'È un indizio di contesto e non dimostra isolamento personale o intenzione di abbandonare.')
    if code == 'H6':
        return (
            'Esamina come vengono accolte le PR dell’autore: attesa della prima risposta umana esterna, '
            'assenza di risposta entro il riferimento e chiusure senza merge.',
            period + f"PR mature utilizzabili: {n('mature_prs')}, minimo {n('min_prs')}; "
            f"attesa minima dalla creazione: {n('maturity_days')} giorni. PR troppo recenti escluse: {n('immature_prs_excluded')}. "
            f"Senza risposta: {n('unresponded_prs')}; quota {n('unresponded_share')} su 1, soglia {n('unresponded_threshold')}. "
            f"Mediana prima risposta: {n('median_first_response_days')} giorni, soglia {n('first_response_threshold_days')} "
            f"(almeno {n('min_prs')} risposte). Chiuse senza merge: {n('closed_without_merge')} su {n('closed_prs')}; "
            f"soglia quota {n('unmerged_threshold')} con almeno {n('min_prs')} PR chiuse. Basta uno dei tre rami.",
            '“Senza risposta” significa entro la data mostrata, non ignorata per sempre. Le risposte successive '
            'non entrano in questa ricostruzione. Rifiuti, ritardi e chiusure possono avere ragioni tecniche; '
            'lo storico completo di riaperture e modifiche non è disponibile.')
    return (
        'Cerca una sequenza: molte interazioni in ingresso sulle PR dell’autore, rispetto alla sua attività abituale, '
        'seguite da un calo dei commit. Tutte le finestre precedono o terminano alla data di riferimento.',
        period + f"Interazioni nella baseline: {n('baseline_incoming')}, minimo {n('min_baseline_incoming')}. "
        f"Periodo del picco: {date(m.get('peak_start'))}–{date(m.get('peak_end'))}; "
        f"interazioni {n('peak_incoming')}, minimo {n('min_peak_incoming')}; rapporto con il tasso abituale "
        f"{n('incoming_ratio')}, soglia {n('incoming_ratio_threshold')}. "
        f"Commit prima del calo: {n('peak_window_commits')}, minimo {n('min_peak_commits')}; "
        f"commit dopo: {n('recent_commits')} nel periodo {date(m.get('decline_start'))}–{date(m.get('decline_end'))}. "
        f"Rapporto dopo/prima: {n('commit_fraction_after_peak')}, massimo {n('max_commit_fraction')}.",
        'La lunga assenza successiva all’ultima attività non viene ricontata come prova di H7. '
        'Perciò un abbandono improvviso può non attivare questa regola. Molte interazioni non dimostrano sovraccarico psicologico.')

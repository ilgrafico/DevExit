"""Passaggio 08: pagina HTML autonoma e file per annotazione/analisi della tesi.

Input: passaggi 03–07. Output: report.html, autori.csv, revisione_manuale.csv,
manifest.json. Non effettua nuove chiamate di rete e non ricalcola euristiche.
"""
import collections
from ragequit.common import csv_write, dump
from ragequit.reporting import HEURISTIC_NAMES, history_details, observed_provisional, render_report
from ragequit.runtime import stage_cli


def criterion_states(criteria):
    """Compact export: missing observations are never recorded as a negative."""
    if not isinstance(criteria, dict) or not criteria:
        return {}
    return {code: ('non_valutabile' if criteria.get(code, {}).get('available') is not True else
                   'attivata' if criteria.get(code, {}).get('triggered') is True else 'non_attivata')
            for code in HEURISTIC_NAMES}


def run(experiment):
    data = experiment.read(3)
    temporal, sentiment, social = (experiment.read(n) for n in (4, 5, 6))
    results = experiment.read(7)['results']
    export_results = [dict(r, **history_details(r, temporal, experiment.params),
                           missing_review_pr_count=len(set(r.get('missing_review_prs') or [])),
                           score_interpretation=('Indice descrittivo provvisorio sui dati osservati; '
                                                 'non probabilità di rage quit.' if observed_provisional(r) else
                                                 'Indice descrittivo sui criteri valutabili; non probabilità di rage quit.'),
                           primary_criterion_states=criterion_states(r.get('heuristics')),
                           robust_criterion_states=criterion_states(r.get('robust_heuristics'))) for r in results]
    assessment_fields = ['assessment_status', 'assessment_presentation', 'social_reference', 'decision_trace',
                         'robust_classification', 'robust_reasons',
                         'observed_score_percent', 'observed_active_count', 'observed_available_count',
                         'observed_coverage_percent', 'robust_score_percent', 'robust_active_count',
                         'robust_available_count', 'robust_coverage_percent', 'score_interpretation',
                         'primary_criterion_states', 'robust_criterion_states']
    history_fields = ['history_eligible', 'history_active_days', 'history_span_days', 'history_active_months',
                      'history_requirements', 'history_eligible_reason', 'recent_profile_sufficient',
                      'baseline_source', 'baseline_window_days', 'baseline_start', 'baseline_end', 'baseline_reason',
                      'baseline_active_days', 'baseline_span_days', 'baseline_active_months',
                      'baseline_gap_samples', 'baseline_completed_gaps_days', 'personal_absence_threshold_days']
    csv_write(experiment.path / 'autori.csv', export_results,
              ['actor', 'login', 'author_names', 'classification', 'observed_classification',
               'review_data_uncertain', 'review_evidence_incomplete', 'missing_review_pr_count',
               'missing_review_prs', 'data_quality_note', 'activity_absence_determinable', 'activity_gap_bounds_days',
               'commits', 'messages', 'last_commit',
               'last_activity', 'commit_gap_days', 'all_activity_gap_days', 'heuristic_compliance_percent',
               'heuristic_active_count', 'heuristic_available_count', 'heuristic_coverage_percent', 'reasons']
              + assessment_fields + history_fields)
    # Non sovrascrivere le annotazioni umane se si deve rigenerare l'HTML.
    review_path = experiment.path / 'revisione_manuale.csv'
    if not review_path.exists():
        eligible = [dict(r, human_label='', reviewer='', evidence_url='', notes='') for r in export_results
                    if r.get('identity') == 'github_user_id' and r.get('commits') and not r.get('bot')]
        csv_write(review_path, eligible,
                  ['actor', 'login', 'classification', 'observed_classification', 'review_data_uncertain',
                   'review_evidence_incomplete', 'missing_review_pr_count', 'missing_review_prs',
                   'data_quality_note', 'heuristic_compliance_percent', 'heuristic_active_count',
                   'heuristic_available_count', 'heuristic_coverage_percent'] + assessment_fields
                  + history_fields + ['human_label', 'reviewer', 'evidence_url', 'notes'])
    histories = [row for row in export_results if 'history_active_days' in row]
    dump(experiment.path / 'manifest.json', {'configuration': experiment.config, 'collection': data['meta'],
          'model': sentiment['model'], 'classification_counts': dict(collections.Counter(r['classification'] for r in results)),
          'observed_classification_counts': dict(collections.Counter(r.get('observed_classification', r['classification']) for r in results)),
          'robust_classification_counts': dict(collections.Counter(r.get('robust_classification', r['classification']) for r in results)),
          'assessment_status_counts': dict(collections.Counter(r.get('assessment_status', 'legacy_unspecified') for r in results)),
          'data_quality': {'authors_with_review_uncertainty': sum(r.get('review_data_uncertain') is True for r in results),
                           'authors_with_incomplete_review_evidence': sum(r.get('review_evidence_incomplete') is True for r in results),
                           'authors_with_provisional_observed_outcome': sum(observed_provisional(r) for r in results),
                           'review_coverage': data['meta'].get('review_coverage'),
                           'review_gaps': data['meta'].get('review_gaps', []),
                           'missing_review_count': None if data['meta'].get('review_gaps') else 0},
          'provenance': {'parent_experiment': experiment.config.get('parent_experiment'),
                         'method_version': experiment.config.get('method_version'),
                         'code_sha256': experiment.config.get('code_sha256')},
          'personal_history': {'eligibility_scope': 'full_observed_commit_history' if histories else None,
                               'requirements': histories[0]['history_requirements'] if histories else None,
                               'authors_with_history_evidence': len(histories),
                               'authors_with_sufficient_history': sum(r.get('history_eligible') is True for r in histories),
                               'baseline_source_counts': dict(collections.Counter(r.get('baseline_source') for r in histories)),
                               'baseline_policy': 'Prefer recent personal window when sufficient, otherwise full observed history; '
                                                  'completed pauses retained and current absence excluded.' if histories else None},
          'stage_outputs': experiment.state(),
          'social_reference_policy': social.get('reference_policy'),
          'social_reference_counts': dict(collections.Counter(r.get('social_reference', {}).get('mode', 'legacy') for r in results)),
          'presentation': {'author_probability': False, 'assessment': 'categorical',
                           'legacy_scores': 'Descriptive ratios retained in JSON/CSV for comparison only; no probability.'},
          'interpretation': 'Candidati da verificare; nessuna probabilità calibrata di rage quitting. '
                            'Gli esiti principali dei casi con incertezza da review mancanti si basano sui dati osservati '
                            'e sono provvisori; la valutazione conservativa resta separata e può essere non determinabile. '
                            'L’indice indica criteri attivati fra quelli valutabili, non certezza o probabilità. '
                            'assenza di dati e assenza di interazioni non sono equivalenti.'})
    render_report(experiment.path, data, results, sentiment['messages'], sentiment['model'],
                  experiment.params, temporal, social)
    experiment.mark(8)


if __name__ == '__main__':
    raise SystemExit(stage_cli(8, __doc__, run))

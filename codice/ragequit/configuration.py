
import math
from .temporal import parameters as temporal_defaults, validate_parameters
from .social import SOCIAL_DEFAULTS, validate_social_parameters
from .classification import TEXT_DEFAULTS


def parameters(overrides=None):
    values = dict(temporal_defaults(), **SOCIAL_DEFAULTS, **TEXT_DEFAULTS)
    unknown = set(overrides or {}) - set(values)
    if unknown:
        raise ValueError('Parametri sconosciuti: ' + ', '.join(sorted(unknown)))
    values.update(overrides or {})
    validate_parameters(values, allow_extra=True)
    validate_social_parameters(values)
    for key, default in TEXT_DEFAULTS.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Parametro numerico positivo richiesto: ' + key)
        if isinstance(default, int) and not isinstance(value, int):
            raise ValueError('Parametro intero richiesto: ' + key)
        if ('fraction' in key or 'coverage' in key or key in ('final_negative_threshold', 'trend_negative_threshold', 'trend_delta')) and value > 1:
            raise ValueError('Parametro frazionario fuori da (0,1]: ' + key)
    if values['trend_messages'] < values['trend_window'] * 3:
        raise ValueError('trend_messages deve contenere almeno tre volte trend_window messaggi.')
    if values['trend_stable_windows'] > values['trend_messages'] - values['trend_window'] + 1:
        raise ValueError('trend_stable_windows supera il numero di medie mobili disponibili.')
    return values

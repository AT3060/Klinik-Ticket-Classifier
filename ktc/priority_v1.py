"""Priority rules v1, kept unchanged so scripts/evaluate_priority.py can compare v1 with v2."""
from __future__ import annotations

import re

CRITICAL_PLACE = r"notfall|notaufnahme|intensiv|operationssaal|\bop\b|kreißsaal|schockraum|intermediate"
CORE_SYSTEM = r"\bpacs\b|\bkis\b|\blis\b|\bris\b|\bpdms\b|patientenakte|telemetrie|monitoring"
PATIENT_SYSTEM = CORE_SYSTEM + r"|labor|befund|medikation|vitalwert|arztbrief"
FAILURE = r"\bnicht\b|\bkein|defekt|ausf[aä]ll|\bhäng|instabil|\bsperr|abst[üu]rz|fehler|offline|\bweg\b|friert"
OUTAGE = r"ausf[aä]ll|\bgesamte?|\balle[rsn]?\b|komplett|sämtlich|mehrere|\bganze[nm]?\b"
MANY_USERS = r"station|abteilung|ambulanz|klinik|mitarbeiter|haus\b"
PATIENT_SAFETY = r"falsche[nm]? patient|verwechs"


def rule_priority_v1(prepared: str) -> str:
    t = (prepared or "").lower()
    has = lambda rx: re.search(rx, t) is not None  # noqa: E731
    place, system, failure = has(CRITICAL_PLACE), has(PATIENT_SYSTEM), has(FAILURE)
    if has(PATIENT_SAFETY) or (has(CORE_SYSTEM) and failure) or (place and has(OUTAGE)):
        return "Critical"
    if (system and failure) or (place and failure) or has(OUTAGE):
        return "High"
    if system or (failure and has(MANY_USERS)):
        return "Medium"
    return "Low"

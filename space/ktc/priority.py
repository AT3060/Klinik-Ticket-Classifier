"""Rule-based priority, evaluated separately from the category model.

Why rules and not a second model: a missed "Critical" is the costly error, and a
service desk must be able to explain why a ticket was escalated. Every result carries
the rule that decided it and all signals found, so a wrong priority can be traced to
one rule (scripts/evaluate_priority.py lists under-triaged tickets per rule).

The rules run on the PREPARED text: abbreviations are annotated ("ITS (Intensivstation)")
and personal data is masked.

Version history (numbers: scripts/evaluate_priority.py, results/priority/):
    v1  7 signals; tuned on a handful of examples.
    v2  more failure words, patient-data integrity, site-wide outages, single user blocked,
        safety hazards, requests. Tuned on train+validation ONLY; the test split was
        evaluated once, after tuning.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PRIORITIES = ["Low", "Medium", "High", "Critical"]
RULES_VERSION = "v2"

SIGNALS: dict[str, str] = {
    # where: areas in which an IT failure directly affects patient care
    "critical_place": r"notfall|notaufnahme|intensiv|operationssaal|\bop\b|\bop-|\bsaal\b|kreißsaal|schockraum"
                      r"|intermediate|narkose|anästhes|herzkatheter|leitst|rettungs|notarzt|dialyse|\bimc\b|überwachung|endoskopie",
    # what: systems without which care stops
    "core_system": r"\bpacs\b|\bkis\b|\blis\b|\bris\b|\bpdms\b|krankenhausinformationssystem|bildarchiv|patientenakte"
                   r"|fallakte|telemetrie|\bctg\b|laborinformationssystem|laborprogramm|laborgeräte|analysegeräte"
                   r"|kurve|medikation|anordnung|narkoseprotokoll|narkosedokumentation|anästhesie-dokumentation"
                   r"|blutbank|patientendaten|vitalwert|röntgen|viewer|aufnahmen|\bhl7\b",
    "patient_system": r"befund|pflegedoku|pflegediagnos|pflegeplanung|op-planung|op-termin|bettendispo|bettenplanung"
                      r"|visite|pathologie|labor|medikament|patientenliste|dokumentationssystem|datenbank|geburt|betten",
    "clinical_admin": r"brief|diktat|spracherkennung|entlass|akte|archiv|termin|pflegeplanung|rezept|konsil",
    "failure": r"\bnicht\b|\bkein|defekt|ausf[aä]ll|ausgefallen|\bhäng|instabil|\bsperr|gesperrt|abst[üu]rz|stürzt|crash"
               r"|fehler|offline|\bweg\b|friert|\btot\b|\bdown\b|unterbroch|bricht|verliert|fehlt|fehlen|\bleer"
               r"|falsch|veraltet|langsam|kriecht|zäh|bluescreen|no boot|dunkel|schwarz|blockiert|\bohne\b"
               r"|(bricht|stürzt|reißt|fällt|schaltet|stürzt) .*\bab\b|(geht|fällt) .*\baus\b"
               r"|abgelaufen|ungültig|qualmt|rauch|kaputt|flacker|flimmer|piept|reagiert|ohne funktion|ohne internet|stehen"
               r"|beschädigt|fehlgeschlagen|unleserlich|verzögert|aussetzer|sporadisch|timeout|verweigert|klappt|\bnix\b"
               r"|startet ständig|schließt sich|springt|ewig|kaum|kauderwelsch|graue|statt|erkennt|überträgt|verloren"
               r"|nur noch|streifig|bruch|aktualisiert|warteschlange|\bzu\b",
    "strong_failure": r"stürzt|abst[üu]rz|crash|friert|nicht (mehr )?erreichbar|nicht verfügbar|startet nicht"
                      r"|ausgefallen|ausf[aä]ll|fällt|nicht (mehr )?(öffnen|aufrufen|angezeigt|an\b)|kommen? nicht"
                      r"|landen nicht|tauchen .*nicht|fehlen|\bleer|verliert|offline|\bweg\b|keine? (werte|daten|zugriff)"
                      r"|unmöglich|bricht .*ab|kein bild|ohne bild|geht .*aus|schaltet sich .*ab|nichts mehr|nicht (mehr )?(aktuell|aktualisiert)"
                      r"|warteschlange|\bhängen\b|falsch|statt|startet ständig",
    "during_procedure": r"während|mitten|laufende",
    "data_integrity": r"falsche[nmrs]? patient|anderen patienten|eines anderen patienten|anderen namen|verwechs"
                      r"|falschen einheiten|in mg statt|dosierung|allergien|ablaufstatus|falsch generiert"
                      r"|wechselwirkung|eine stunde (daneben|verschoben)|zeiten der gaben",
    "outage": r"ausf[aä]ll|ausgefallen|\bgesamte?|\balle[rsn]?\b|komplett|sämtlich|mehrere|\bganze[nmrs]?\b|überall",
    "site_wide": r"ganze[nms]? haus|im ganzen haus|gesamte[nmrs]? (haus|op|bereich)|mehrere stationen|alle stationen"
                 r"|beide[nr]? standort|standorte|alle rechner|überall|komplett offline|alle verbindungen|mehreren stationen"
                 r"|nichts geht mehr|ganze[nr]? station|ganzen station|ganze[nm]? op|radiologie komplett",
    "slow_only": r"langsam|kriecht|ruckelt|zäh",
    "network": r"netz|wlan|funk(netz|verbindung|abdeckung|strecke)|\bfunk\b|\blan\b|internet|\bvpn\b|verbindung|server|switch|router|\bdns\b|offline|citrix"
               r"|\bvdi\b|virtuell|leitung|standort|außenstelle|access point",
    "network_unit": r"labor|radiologie|station|pflege|apotheke|rechenzentrum|\brz\b|standort|außenstelle"
                    r"|teleradiologie|rohrpost|kinderklinik|verbund|notarzt|telefone|verwaltung|haus [a-z]\b",
    "safety_hazard": r"rauch|qualm|verschmort|verbrannt|bläht|brand",
    "medication_id": r"medikament|armband|blutentnahme|patientenetikett|probe",
    "access_block": r"gesperrt|abgelaufen|komme? .*nicht (mehr )?(rein|ins)|nicht (mehr )?(anmelden|einloggen)"
                    r"|kein login|blockiert|ausgesperrt|ungültig|abgelehnt|nicht akzeptiert|vergessen|deaktiviert"
                    r"|nicht gefunden|unbekannt|keine berechtigung|rolle fehlt|keine rechte|rechte fehlen"
                    r"|anmeldung .*(nicht|fehl)|login|einloggen|klappt .*nicht|entsperren|zurücksetzen|vertippt|verweigert"
                    r"|token|einmalcode|code\b|bestätigung|deaktivier|entzieh|verlassen|ausgeschieden|\bsperren",
    "emergency_access": r"notfall-?(login|zugang)|break-glass|leitstand|narkose|anästhes",
    "security_incident": r"jemand(em)? anderem? (hat|geändert)|ich war das nicht|patienten anderer stationen",
    "request": r"\bbitte\b.*(bestellen|anlegen|einrichten|installieren|freischalten|beantragen|aktualisieren"
               r"|ergänzen|verlängern|austauschen|ersetzen|tauschen|liefern|aktivieren|abschaffen)"
               r"|braucht (ab|für|morgen|einen|eine)|benötigt|ab montag|nächste woche|ab dem|beantragen"
               r"|wie bekomme ich|\bbitte .* (für|zugriff|rechte|zugang|account|konto|benutzer)",
    "peripheral": r"\bmaus\b|tastatur|headset|lautsprecher|toner|beamer|webcam|kopierer|plotter|ladekabel|\busb"
                  r"|dokumentenkamera|papier|fußschalter|halterung",
    "workstation": r"\bpc\b|computer|rechner|laptop|thin client|arbeitsplatz|bildschirm|monitor|kartenlese|terminal"
                   r"|tablet|visitenwagen|handy|telefon|drucker|scanner|docking|festplatte|\bakku|kiste|gerät"
                   r"|windows|programm|software|anwendung|app\b",
    "many_users": r"station|abteilung|ambulanz|klinik|mitarbeiter|haus\b",
}
_RX = {k: re.compile(v) for k, v in SIGNALS.items()}


@dataclass
class PriorityResult:
    priority: str
    rule: str                                   # the rule that decided the level
    signals: list[str] = field(default_factory=list)


# Ordered: the first matching rule decides. (name, level, condition on the signal set)
RULES = [
    ("patient_data_integrity", "Critical", lambda s: "data_integrity" in s and ({"core_system", "patient_system"} & s)),
    ("core_system_down", "Critical", lambda s: {"core_system", "strong_failure"} <= s and "slow_only" not in s),
    ("critical_place_during_procedure", "Critical", lambda s: {"critical_place", "failure", "during_procedure"} <= s),
    ("critical_place_network_down", "Critical", lambda s: {"critical_place", "network", "failure"} <= s and "slow_only" not in s),
    ("critical_place_outage", "Critical", lambda s: {"critical_place", "outage"} <= s and "failure" in s),
    ("site_wide_outage", "Critical", lambda s: {"site_wide", "network", "failure"} <= s and "slow_only" not in s),
    ("emergency_access_blocked", "Critical", lambda s: {"emergency_access", "access_block"} <= s),
    ("request", "Low", lambda s: "request" in s and not ({"access_block", "strong_failure"} & s)),
    ("core_system_impaired", "High", lambda s: {"core_system", "failure"} <= s),
    ("critical_place_failure", "High", lambda s: {"critical_place", "failure"} <= s),
    ("safety_hazard", "High", lambda s: "safety_hazard" in s),
    ("security_incident", "High", lambda s: "security_incident" in s),
    ("medication_id_failure", "High", lambda s: {"medication_id", "failure"} <= s),
    ("unit_network_failure", "High", lambda s: {"network", "network_unit", "failure"} <= s),
    ("outage", "High", lambda s: {"outage", "failure"} <= s and ({"network", "core_system"} & s)),
    ("patient_system_failure", "High", lambda s: {"patient_system", "strong_failure"} <= s),
    ("user_blocked", "Medium", lambda s: "access_block" in s),
    ("patient_system_issue", "Medium", lambda s: {"patient_system", "failure"} <= s),
    ("clinical_admin_issue", "Medium", lambda s: {"clinical_admin", "failure"} <= s),
    ("peripheral_issue", "Low", lambda s: "peripheral" in s),
    ("workstation_failure", "Medium", lambda s: {"workstation", "failure"} <= s),
    ("network_issue", "Medium", lambda s: {"network", "failure"} <= s),
    ("failure_many_users", "Medium", lambda s: {"failure", "many_users"} <= s),
]


def signals_of(prepared: str) -> list[str]:
    t = (prepared or "").lower()
    return [name for name, rx in _RX.items() if rx.search(t)]


def explain_priority(prepared: str) -> PriorityResult:
    """Priority plus the rule that decided it and all signals found in the text."""
    found = signals_of(prepared)
    s = set(found)
    for name, level, cond in RULES:
        if cond(s):
            return PriorityResult(level, name, found)
    return PriorityResult("Low", "default", found)


def rule_priority(prepared: str) -> str:
    return explain_priority(prepared).priority

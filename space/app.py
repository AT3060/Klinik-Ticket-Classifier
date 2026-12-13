"""Hugging Face Space: German hospital IT ticket classifier (int8 ONNX on CPU, free hardware).

Same code as the API (ktc/ package): preprocessing, decision policy, priority rules.
Set the Space variable MODEL_REPO to the model to serve; the thresholds come from the
model's policy.json (chosen on the validation split), not from this file.
"""
import json
import os
from pathlib import Path

import gradio as gr
from huggingface_hub import snapshot_download

from ktc.predictor import OnnxBackend, Policy, TicketClassifier

MODEL_REPO = os.environ.get("MODEL_REPO", "Areftawana3/klinik-ticket-classifier-v2-int8")
model_dir = Path(os.environ.get("MODEL_DIR") or snapshot_download(MODEL_REPO))
policy_file = model_dir / "policy.json"
policy = Policy(**json.loads(policy_file.read_text())) if policy_file.exists() else Policy()
clf = TicketClassifier(OnnxBackend(model_dir), policy)

BADGE = {"Low": "🟢 Low", "Medium": "🟡 Medium", "High": "🟠 High", "Critical": "🔴 Critical"}
RULE_TEXT = {
    "patient_data_integrity": "patient data shown for the wrong patient or with wrong values",
    "core_system_down": "a core clinical system (KIS, PACS, LIS, PDMS …) is down",
    "critical_place_during_procedure": "failure during a procedure in a critical area",
    "critical_place_network_down": "network down in a critical area (OP, ITS, ZNA …)",
    "critical_place_outage": "outage in a critical area",
    "site_wide_outage": "outage across stations, buildings or sites",
    "emergency_access_blocked": "emergency or anaesthesia access blocked",
    "core_system_impaired": "a core clinical system is impaired",
    "critical_place_failure": "failure in a critical area",
    "safety_hazard": "physical safety hazard (smoke, burning smell, swollen battery)",
    "security_incident": "possible security incident",
    "medication_id_failure": "medication or patient-ID device failing",
    "unit_network_failure": "network failure for a whole unit",
    "outage": "outage affecting several users",
    "patient_system_failure": "clinical application failing",
    "request": "request (new account, rights, equipment)",
    "user_blocked": "one user cannot log in or is blocked",
    "patient_system_issue": "clinical application issue",
    "clinical_admin_issue": "documentation/admin application issue",
    "peripheral_issue": "peripheral device (mouse, keyboard, headset …)",
    "workstation_failure": "one workstation or device failing",
    "network_issue": "network issue for one user or room",
    "failure_many_users": "failure affecting a unit",
    "default": "no escalation signal found",
    "invalid_input": "no usable text",
}


def classify(ticket):
    p = clf.classify(ticket)
    if p.decision == "invalid":
        return {}, "⚪ –", "**Keine verwertbare Eingabe** – bitte den Ticket-Text eingeben.", ""
    decision = (f"✅ **Automatisch zuordnen:** {p.category}" if p.decision == "auto" else
                f"👀 **Zur manuellen Sichtung** (Vorschlag: {p.suggestion}; Sicherheit {p.confidence:.2f}, "
                f"Abstand zur zweiten Kategorie {p.margin:.2f})")
    prio = f"{BADGE[p.priority]} – {RULE_TEXT.get(p.priority_rule, p.priority_rule)}"
    return p.probabilities, prio, decision, p.prepared_text


EXAMPLES = [
    "PACS-Bildarchiv lässt sich nicht öffnen.",
    "Gesamte ITS ohne Netzwerk.",
    "Das Ding vor mir bleibt schwarz, obwohl das Lämpchen grün leuchtet.",
    "Homeoffice: der Tunnel baut sich nicht auf.",
    "Brauche für die neue Kollegin aus der Gyn einen Zugang, sie fängt Montag an.",
    "Das KIS friert beim Öffnen der Fallakte ein.",
    "Frau Schmidt (geb. 03.04.1956) kann ihre Befunde im KIS nicht sehen.",
    "Der Netzwerkdrucker auf Station 3 ist nicht erreichbar.",
    "Die Heizung in Zimmer 312 wird nicht warm.",
]

with gr.Blocks(title="Klinik-Ticket-Klassifikator") as demo:
    gr.Markdown(
        "# 🏥 Klinik-Ticket-Klassifikator\n"
        "Sorts **German hospital IT tickets** into *Hardware*, *Software/Kliniksystem*, *Access/Identity* or "
        "*Netzwerk*. If the model is not sure (thresholds chosen on a validation split), the ticket goes to "
        "**manual review** instead of being routed. Priority comes from transparent rules, shown with the "
        "rule that decided it.\n\n"
        "Try your own wording, abbreviations (ITS, ZNA, KIS, PACS …), typos, or a ticket that is not about IT."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Ticket-Text", lines=4, placeholder="z. B. Kein WLAN auf der ITS, Tablets offline")
            btn = gr.Button("Klassifizieren", variant="primary")
            gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column():
            out_dec = gr.Markdown()
            out_cat = gr.Label(label="Kategorie (Wahrscheinlichkeiten)", num_top_classes=4)
            out_prio = gr.Textbox(label="Priorität (regelbasiert)")
            out_pre = gr.Textbox(label="What the model sees (abbreviations annotated, personal data masked)")
    btn.click(classify, inp, [out_cat, out_prio, out_dec, out_pre])
    inp.submit(classify, inp, [out_cat, out_prio, out_dec, out_pre])
    gr.Markdown(
        f"Model: `{MODEL_REPO}` · thresholds: confidence ≥ {policy.min_confidence:.2f}, "
        f"margin ≥ {policy.min_margin:.2f}, temperature {policy.temperature:.2f} · "
        "[Code, data and evaluation](https://github.com/AT3060/Klinik-Ticket-Classifier) · "
        "Synthetic data, not for clinical use."
    )

if __name__ == "__main__":
    demo.launch()

---
title: Klinik-Ticket-Klassifikator
emoji: 🏥
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: German hospital IT tickets → category, priority, review flag
---

# Klinik-Ticket-Klassifikator

Classifies German hospital IT support tickets into *Hardware*, *Software/Kliniksystem*,
*Access/Identity* or *Netzwerk*, decides whether the ticket can be routed automatically or
needs a human, and assigns a rule-based priority with the rule that decided it.

Code, data and evaluation: [github.com/AT3060/Klinik-Ticket-Classifier](https://github.com/AT3060/Klinik-Ticket-Classifier)

Portfolio project with synthetic tickets; not for clinical use.

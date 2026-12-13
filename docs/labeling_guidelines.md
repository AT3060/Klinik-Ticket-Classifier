# Labelling guidelines

Each ticket has one **category** and one **priority**. Labels were assigned by reading the ticket against these
rules, not by running the priority rules of the code, so that the rules can be evaluated against them.

## Category

| Category | The ticket is mainly about … | Typical examples |
|---|---|---|
| Hardware | a physical device or its consumables | PC does not start, monitor dark, printer jam, scanner, card reader, docking station, battery, toner |
| Software/Kliniksystem | an application or its data, including clinical systems | KIS/PACS/LIS/RIS/PDMS errors, missing or wrong data, crashes, slow application, Office, interfaces (HL7) |
| Access/Identity | who may use what | login, password, locked or expired account, MFA codes, rights and roles, new or removed accounts |
| Netzwerk | the connection between systems | LAN, WLAN, VPN, internet, DNS, DHCP, firewall, servers unreachable, site links |

**Tie-breaking.** Label the *cause* when the ticket names it, otherwise the *first thing that has to be fixed*:
- "Netzwerkdrucker nicht erreichbar" → Netzwerk; "Drucker zieht kein Papier ein" → Hardware.
- "Ich sehe die Medikation nicht, meine Rolle hat falsche Rechte" → Access/Identity, although the symptom is in
  the software.
- A clinical system that is unreachable from one area only → Netzwerk; unreachable for everyone with an error
  message → Software/Kliniksystem.

Tickets where two categories remain defensible after these rules are **not** in the main dataset; they are
collected in `ambiguous.jsonl` with all acceptable categories.

## Priority

Decide by the effect on **patient care** first, then the **number of people** affected, then whether a
**workaround** exists.

| Priority | When | Examples |
|---|---|---|
| **Critical** | Patient care or patient safety is affected now: a core clinical system is down (KIS, PACS, LIS, PDMS, patient record, telemetry, CTG, anaesthesia documentation), patient data is wrong or shown for the wrong patient, the network is down in a critical area (OP, ITS/IMC, ZNA, Kreißsaal, cath lab, dialysis) or across stations/buildings/sites, a failure happens during a procedure. | "Im PDMS fehlen die Vitalwerte der Nacht", "Befunde im PACS dem falschen Patienten zugeordnet", "Gesamte ITS ohne Netzwerk" |
| **High** | Clinical work is impaired for a team or in a critical area, but care can continue with effort: a clinical system is slow or partly broken, a device fails in a critical area, a whole unit has network problems, medication or patient-ID devices fail, a physical safety hazard (smoke, swollen battery), a possible security incident. | "RIS stürzt beim Terminieren ab", "Drucker in der Notaufnahme zieht kein Papier ein", "Laptop-Akku bläht sich auf" |
| **Medium** | One person cannot work normally, or a non-critical unit is affected: locked or expired account, a workstation or its main device fails, a documentation or admin application fails, network problems for one room or user. | "Mein Konto ist gesperrt", "PC im Arztzimmer startet nicht", "VPN trennt sich im Homeoffice" |
| **Low** | Requests and minor issues with a workaround: new accounts or rights for later, equipment orders, consumables, peripherals (mouse, keyboard, headset), cosmetic problems, non-clinical applications. | "Neue Assistenzärztin braucht ab Montag Zugang", "Bitte neuen Toner", "Maus reagiert nicht" |

**When in doubt between two levels**, choose the higher one if a patient could be affected, otherwise the lower one.

## Writing styles (field `style`)

| Style | Meaning |
|---|---|
| standard | complete sentence, usual terms |
| colloquial | lowercase, informal, typos ("drucker stat 6 sagt papierstau") |
| abbreviation | dense clinical/IT abbreviations ("ZNA-Drucker streikt", "ITS: Funk seit 5 Uhr gestört") |
| hard | describes the problem without the usual keywords ("Das Ding vor mir bleibt schwarz …") |

## Known limits of these labels

- One annotator; no inter-annotator agreement was measured. Before using the data for decisions, a second person
  should label a sample (for example 100 tickets) and Cohen's κ should be reported per field.
- Priority depends on context the ticket often does not state (time of day, number of affected users). The labels
  use only what the text says.

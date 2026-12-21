---
license: apache-2.0
language:
- en
task_categories:
- text-classification
tags:
- synthetic
- it-support
- helpdesk
- ticket-triage
size_categories:
- 1K<n<10K
pretty_name: IT Ticket Triage (synthetic)
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---

# IT Ticket Triage (synthetic)

> **Every ticket in this dataset is synthetic.** It was generated from hand-written templates.
> No real user, company or ticket data is included.

Each row is an IT helpdesk ticket (subject + body) labelled with one **category** and one **priority**.
It was built to fine-tune and evaluate small LLMs on ticket triage; see the companion model
[`shreyabatra6/granite-3.3-2b-instruct-it-ticket-triage-lora`](https://huggingface.co/shreyabatra6/granite-3.3-2b-instruct-it-ticket-triage-lora).

## Fields

| field | type | description |
|---|---|---|
| `id` | string | stable ticket id |
| `subject` | string | ticket subject line |
| `body` | string | ticket text (greeting, problem, details, impact, sign-off) |
| `category` | string | one of Hardware, Software, Network, Access/Accounts, Email, Security, Printer, Other |
| `priority` | string | one of Low, Medium, High, Critical |
| `source` | string | `template` or `llm` |
| `template_id` | string | `category/issue/problem` template used (template rows only); for analysis |

## Splits

| split | rows |
|---|---:|
| train | 3218 |
| validation | 374 |
| test | 404 |

## Labels

| Category | definition | train | val | test |
|---|---|---:|---:|---:|
| Hardware | laptops, desktops, monitors, docks, peripherals, phones (not printers) | 443 | 54 | 51 |
| Software | applications and the OS: crashes, errors, installs, updates, licenses | 617 | 67 | 71 |
| Network | Wi-Fi, LAN, VPN, internet, DNS, slow or dropping connections | 395 | 61 | 59 |
| Access/Accounts | logins, passwords, MFA, lockouts, permissions, access requests | 566 | 64 | 94 |
| Email | mailboxes, Outlook, sending/receiving mail, calendars, distribution lists | 365 | 38 | 39 |
| Security | phishing, malware, suspicious activity, lost/stolen devices, data exposure | 262 | 30 | 33 |
| Printer | printers, scanners, copiers: jams, queues, drivers, print quality | 306 | 34 | 29 |
| Other | general or non-IT requests: facilities, furniture, questions, onboarding logistics | 264 | 26 | 28 |

| Priority | definition | train | val | test |
|---|---|---:|---:|---:|
| Low | minor issue or request, workaround exists, no deadline | 725 | 86 | 91 |
| Medium | work is slowed but can continue; fix within days | 1219 | 143 | 160 |
| High | a person or team is blocked, or a deadline is at risk; fix today | 927 | 107 | 115 |
| Critical | company-wide outage, active security incident, or executive/customer impact; fix now | 347 | 38 | 38 |

## How it was built

1. **Generation.** 4000 tickets. Each ticket picks a category, a priority (with realistic
   imbalance: Critical is rare, Security skews high, Other skews low) and a problem template. Priority is
   expressed through three latent factors, each with varied wording or left implicit: *who is affected*,
   *whether they can still work* and *any deadline*. Tickets vary in style (formal, casual, terse,
   frustrated, mobile, non-native phrasing), length and typos. Some mention other categories' vocabulary
   ("Outlook" in a Wi-Fi ticket), and "URGENT" appears on some routine tickets too.
2. **Label noise.** 3% of priorities were moved one level up or down to mimic
   annotator disagreement.
3. **Exact dedupe.** 4 duplicates removed (normalized subject+body hash).
4. **Split.** About 80/10/10, seed 42, split method: template held out (StratifiedGroupKFold on category+priority). Validation and test only contain problem templates that never appear in train, so scores measure generalisation to unseen phrasing rather than memorisation.
5. **Leakage check.** MinHash (128 permutations, word 3-grams).
   Validation/test tickets with estimated Jaccard similarity >= 0.8 to any training ticket were
   dropped (validation: 0, test: 0).
   Remaining test tickets vs. their most similar training ticket: median 0.18,
   90th percentile 0.25, max 0.367.

## Limitations

- Templated text is more regular than real tickets, so models score higher here than they would on real
  helpdesk data. Treat scores as a comparison between methods on the same data, not as real-world accuracy.
- Priority is subjective; the deliberate label noise caps achievable priority accuracy at roughly
  97%.
- English only, office-IT context.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("shreyabatra6/it-ticket-triage")
print(ds["train"][0])
```

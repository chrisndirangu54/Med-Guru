# Med-Guru

Clinical and Staffing track | Hackathon prototype

Med-Guru helps clinicians and duty managers reduce documentation and administrative workload. All demo records are fictional. No model may invent patient values, recommend treatment, or approve a record.

## Architecture

- Local-first medical documentation advisor: MedGemma via LM Studio's OpenAI-compatible API.
- Optional fallback: Claude through the Anthropic API, enabled explicitly for synthetic data only. The interface must identify the actual provider; Claude is not MedGemma.
- FastAPI backend; deterministic medicine-request completeness checks and staff eligibility checks.
- All outputs are drafts or recommendations pending clinician/duty-manager review. No automatic approval or scheduling.

## Run locally

1. Install Python 3.11+ and [LM Studio](https://lmstudio.ai/).
2. Load a compatible MedGemma model in LM Studio (model weights are subject to Google's separate terms). Start the local server on port 1234. Keep it bound to loopback.
3. Copy `.env.example` to `.env`. Set `LM_STUDIO_MODEL` to the exact identifier shown by `GET http://127.0.0.1:1234/v1/models`.
4. Run:

```sh
python -m venv .venv
# Activate the virtual environment for your operating system.
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the dashboard, or http://127.0.0.1:8000/docs for the interactive API demo. Use only invented clinical records.

Claude is disabled by default. To enable it, set `ALLOW_CLAUDE_FALLBACK=true`, `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` (a model ID available to your account). A fallback request must also explicitly permit cloud processing; it may incur charges. Never commit credentials.

## Workflows

- Clinical notes: structured documentation suggestions tied to verbatim source excerpts; no autonomous clinical advice. Clinicians must independently check all suggestions.
- Medicine requests: report missing required fields and attachment references. Presence does not prove document authenticity or completeness.
- Staffing: filter by supplied qualifications, availability, conflicts and rest eligibility. Unknown eligibility is not treated as eligible.

## Limitations

This is a local synthetic-data prototype, not a clinically validated medical device or production hospital system. The dashboard records simulated decisions and an inspectable SQLite review journal. Reviewer names and roles are self-attested and are not authentication. No decisions trigger real clinical or staffing actions. Production authentication, tamper-evident audit storage, validated clinical workflows, attachment scanning, real rota integration, and independent clinical evaluation are required before deployment. Keep the server on loopback. The local database contains demo input and output; delete med_guru.db to reset the demonstration. Public source does not grant rights to third-party model weights; hospital donation and licensing require explicit agreement.

## Evaluation plan

Compare manual vs assisted review time, missed documentation fields, unsupported suggestions, staffing eligibility violations and clinician acceptance. Targets are not measured results.

## Demo walkthrough

Open the dashboard and select a workflow. Each contains a fictional example; confirm fictional-data use before submitting. Clinical review shows exact source evidence and the actual model provider. Medicine request review blocks simulated acceptance if any required checklist field is missing. Staffing review permits selection only from eligible candidates. Record a self-attested reviewer, rationale and simulated decision; inspect the review journal afterward. The local database path can be overridden with MED_GURU_DB.

Run automated tests with `python -m pytest -q`. AI calls are mocked in tests; live LM Studio and Claude require separate validation.

The dashboard uses plain HTML, CSS and JavaScript served by FastAPI to keep setup dependency-light. It does not yet include voice transcription, real attachment verification or an authenticated multi-user workflow.

### Source-preserving SOAP and timed rota

The clinical dashboard extracts explicitly labelled S/O/A/P lines verbatim, leaves unlabelled lines visible for clinician classification, and shows missing sections rather than guessing clinical facts. This is not an automatic medical interpretation. The standalone endpoint is POST /clinical/soap-draft.

The staffing dashboard now uses timezone-aware shift intervals and explicitly supplied fictional minimum rest hours. It checks full availability coverage, known schedule completeness, qualifications, overlapping assignments, and rest both before and after the requested shift. The standalone endpoint is POST /staffing/timed-replacements. The original flag-based endpoint remains available for compatibility. Eligible staff are sorted by ID, not ranked by clinical merit.

The 8-hour demo policy is illustrative, not a legal or hospital staffing standard. No real shifts are assigned. 

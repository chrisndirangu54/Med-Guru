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

Open http://127.0.0.1:8000/docs for the interactive API demo. Use only invented clinical records.

Claude is disabled by default. To enable it, set `ALLOW_CLAUDE_FALLBACK=true`, `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` (a model ID available to your account). A fallback request must also explicitly permit cloud processing; it may incur charges. Never commit credentials.

## Workflows

- Clinical notes: structured documentation suggestions tied to verbatim source excerpts; no autonomous clinical advice. Clinicians must independently check all suggestions.
- Medicine requests: report missing required fields and attachment references. Presence does not prove document authenticity or completeness.
- Staffing: filter by supplied qualifications, availability, conflicts and rest eligibility. Unknown eligibility is not treated as eligible.

## Limitations

This is a local synthetic-data prototype, not a clinically validated medical device or production hospital system. Authentication, durable approvals, audit storage, attachment scanning, real rota integration, and independent clinical evaluation are required before any deployment. The prototype intentionally does not offer a final approval endpoint. Public source does not grant rights to third-party model weights; hospital donation and licensing require explicit agreement.

## Evaluation plan

Compare manual vs assisted review time, missed documentation fields, unsupported suggestions, staffing eligibility violations and clinician acceptance. Targets are not measured results.

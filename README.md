# Med-Guru

Clinical and Staffing track | Fictional-data hackathon prototype

Med-Guru assists clinical documentation, pharmacy request checks and shift coverage. MedGemma via LM Studio is primary; Claude is an explicit per-request, opt-in fallback. All results are proposals. No actual hospital action is taken and no real patient data may be used.

## Local setup

Install Python 3.11+ and LM Studio. Load a compatible MedGemma model under Google's model terms, start the local server on port 1234, and copy .env.example to .env. Set LM_STUDIO_MODEL to the exact identifier from GET http://127.0.0.1:1234/v1/models. On CPU-only machines, raise LM_STUDIO_TIMEOUT (seconds, default 120); a 4B model can take several minutes per review.

```sh
python -m venv .venv
# Activate your virtual environment.
pip install -r requirements.txt
# Optional local voice transcription (first use downloads Whisper weights):
pip install -r requirements-whisper.txt
python auth.py demo-clinician clinician
python auth.py demo-pharmacy pharmacist
python auth.py demo-rota duty_manager
python auth.py demo-evaluator evaluator
uvicorn app:app --host 127.0.0.1 --port 8000
```

For local demos only, ALLOW_SELF_REGISTRATION=true shows a Create account button on the sign-in page; anyone who can reach the server can then create an account with any role, so leave it false (the default) on shared machines. Registration never overwrites an existing username. Each account requires a separately entered 12+ character password. No default credentials. Open http://127.0.0.1:8000 and sign in. Browser bearer tokens are held in memory and expire after 8 hours; logout revokes them. Account provisioning/reset revokes all sessions for that username. Swagger at /docs documents endpoints; use the login response token in Authorization: Bearer for protected requests (curl or your API client).

Claude is disabled by default. Set ALLOW_CLAUDE_FALLBACK=true, ANTHROPIC_API_KEY and ANTHROPIC_MODEL only if needed. Each clinical request must separately opt in. It may incur charges. Never commit credentials, model weights or databases.

## Workflows

- **Clinical:** upload fictional audio (local faster-whisper, 25 MiB and 10-minute limits), edit transcript, review original source and evidence, extract explicitly labelled SOAP sections and optionally classify unlabelled lines by ID. Invalid classifications leave the original text unclassified. No new clinical words are inserted by classification. Clinician verifies the note and records a simulated decision.
- **Pharmacy:** upload a fictional PDF or UTF-8 TXT (5 MiB maximum, 50 PDF pages). Check structure and SHA-256; metadata only is retained. An upload and required fields are necessary to accept a new dashboard review. The pharmacist must inspect the original independently. No authenticity, malware or clinical-content verification is claimed.
- **Staffing:** CP-SAT maximises coverage and then minimises peak new assignment minutes, checking qualifications, complete schedules, availability, overlap, rest before/after and between proposed shifts, and a supplied cap on new work. Uncovered shifts are explicit. The simulated acceptance endpoint rejects uncovered proposals; no real assignments. Demo rest and hour caps are illustrative.
- **Evaluation:** evaluator enters observed manual and assisted times for fictional cases, unsupported values, missed fields and trust ratings. Summary reports medians and paired time reductions. No fabricated outcome values.
- **Review journal:** SQLite stores fictional inputs, outputs, decisions and timestamps; authenticated reviewer name/role must match the decision. Roles restrict access to their workflow; same-role users share records in this demo.

## MedGemma vs Claude comparison

Clinicians can run the same fictional note through MedGemma (local) and Claude (cloud) side by side with **Compare MedGemma vs Claude**. Both run concurrently; the result shows each model's time, JSON validity, suggestions returned, suggestions whose quoted evidence was verified in the note, suggestions dropped for unverifiable quotes, tokens, estimated Claude cost, and where the two agree. Every run is stored; **Comparison summary** aggregates them (success rate, median time, mean verified suggestions, total cost, median quote overlap).

Enable with ALLOW_CLAUDE_COMPARISON=true and ANTHROPIC_API_KEY. ANTHROPIC_MODEL defaults to claude-opus-5-5 and ANTHROPIC_EFFORT to medium. Each run needs a separate per-request cost confirmation and sends the note to Anthropic, so use fictional notes only. Claude responses use structured outputs (schema-constrained JSON) and server-side refusal fallback. Cost estimates use list prices in app.py and may not match your bill.

## Docker

Docker does not run LM Studio itself. Copy .env.example to .env and configure the model. LM Studio must be reachable from the container (host.docker.internal); on platforms where the loopback-only listener is inaccessible, configure LM Studio to listen on an appropriate host interface, restrict access with firewall and authentication, and set DOCKER_LM_STUDIO_BASE_URL accordingly. Never expose an unauthenticated model server to the internet.

```sh
docker compose up --build -d
docker compose exec med-guru python auth.py demo-clinician clinician
docker compose exec med-guru python auth.py demo-pharmacy pharmacist
docker compose exec med-guru python auth.py demo-rota duty_manager
docker compose exec med-guru python auth.py demo-evaluator evaluator
```

Set WITH_WHISPER=true in .env and rebuild to include optional transcription dependencies. The host port is bound to loopback; named volume stores database and Whisper cache. Run docker compose down to stop; down -v destroys the fictional demo data.

## Evaluation and testing

Run python -m pytest -q. GitHub Actions runs regression tests; model inference and audio transcription are mocked in automated tests. Follow EVALUATION.md for real usability measurements on fictional scenarios.

## Limitations

This is not a clinically validated system or a medical device. Authentication is a local prototype (PBKDF2 hashes, revocable bearer sessions, in-process login throttling), not a complete hospital identity system. Production requires HTTPS, network controls, stronger distributed rate limiting, account administration, record-level permissions, tamper-evident audit, backups, sandboxed malware scanning, attachment authenticity checks and independent clinical/security validation. Older simulated reviews are not evidence of verified identity; reset the database before evaluation. Public code does not grant rights to third-party model weights; confirm licensing and donation terms with the hospital.

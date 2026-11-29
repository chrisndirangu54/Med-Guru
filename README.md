# Med-Guru

Clinical and Staffing track | Fictional-data hackathon prototype

Med-Guru assists clinical documentation, pharmacy request checks and shift coverage. Clinical note review and SOAP classification use Claude (Anthropic cloud API), which must be enabled on the server and confirmed on every request. All results are proposals. No actual hospital action is taken and no real patient data may be used.

## Local setup

Install Python 3.11+ and copy .env.example to .env.

```sh
python -m venv .venv
# Activate your virtual environment.
pip install -r requirements.txt
# Optional local voice transcription (first use downloads Whisper weights):
pip install -r requirements-whisper.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

For a local fictional-data demo, the sample .env.example enables ALLOW_SELF_REGISTRATION=true. Copy it to .env on a fresh installation; if you already have a .env, edit that setting directly and restart the server. Open the sign-in page, click **Create account**, pick a demo role, enter a username and matching password, and confirm fictional-demo use. Successful registration signs you in immediately. The Create account button remains visible even when disabled and explains how to enable it. Anyone who can reach a registration-enabled server can select any demo role. Keep the app bound to loopback and set ALLOW_SELF_REGISTRATION=false on shared machines; the server defaults to false when the setting is omitted. With registration disabled, an operator can provision accounts using python auth.py demo-clinician clinician (or pharmacist, duty_manager, evaluator as appropriate). Registration never overwrites an existing username. Each account requires a separately entered 12+ character password. No default credentials. Open http://127.0.0.1:8000 and sign in. Browser bearer tokens are held in memory and expire after 8 hours; logout revokes them. Account provisioning/reset revokes all sessions for that username. Swagger at /docs documents endpoints; use the login response token in Authorization: Bearer for protected requests (curl or your API client).

Claude is disabled by default. To enable clinical review, set ALLOW_CLAUDE=true and ANTHROPIC_API_KEY. ANTHROPIC_MODEL defaults to claude-opus-5-5 and ANTHROPIC_EFFORT to medium. Each clinical request must also tick the cloud-processing box; without both, review returns 503 and nothing is sent. Every review sends the note to Anthropic and incurs charges, so use fictional notes only. Responses use structured outputs (schema-constrained JSON) and server-side refusal fallback. The dashboard shows an estimated cost per review from list prices in app.py, which may not match your bill. Never commit credentials, model weights or databases.

## Workflows

- **Clinical:** upload fictional audio (local faster-whisper, 25 MiB and 10-minute limits), edit transcript, review original source and evidence, extract explicitly labelled SOAP sections and optionally classify unlabelled lines by ID. Invalid classifications leave the original text unclassified. No new clinical words are inserted by classification. Clinician verifies the note and records a simulated decision.
- **Pharmacy:** upload a fictional PDF or UTF-8 TXT (5 MiB maximum, 50 PDF pages). Check structure and SHA-256; metadata only is retained. An upload and required fields are necessary to accept a new dashboard review. The pharmacist must inspect the original independently. No authenticity, malware or clinical-content verification is claimed.
- **Staffing:** CP-SAT maximises coverage and then minimises peak new assignment minutes, checking qualifications, complete schedules, availability, overlap, rest before/after and between proposed shifts, and a supplied cap on new work. Uncovered shifts are explicit. The simulated acceptance endpoint rejects uncovered proposals; no real assignments. Demo rest and hour caps are illustrative.
- **Evaluation:** evaluator enters observed manual and assisted times for fictional cases, unsupported values, missed fields and trust ratings. Summary reports medians and paired time reductions. No fabricated outcome values.
- **Review journal:** SQLite stores fictional inputs, outputs, decisions and timestamps; authenticated reviewer name/role must match the decision. Roles restrict access to their workflow; same-role users share records in this demo.

## Docker

Copy .env.example to .env and configure Claude as above. The container needs outbound HTTPS to api.anthropic.com.

```sh
docker compose up --build -d
docker compose exec med-guru python auth.py demo-clinician clinician
docker compose exec med-guru python auth.py demo-pharmacy pharmacist
docker compose exec med-guru python auth.py demo-rota duty_manager
docker compose exec med-guru python auth.py demo-evaluator evaluator
```

The image always includes transcription: faster-whisper and the WHISPER_MODEL weights (default base, about 140 MB) are downloaded at build time, and the container runs with HF_HUB_OFFLINE=1, so transcription works without internet access. After changing WHISPER_MODEL in .env, rebuild with docker compose up --build -d. The host port is bound to loopback; the named volume stores the databases. Run docker compose down to stop; down -v destroys the fictional demo data.

## Evaluation and testing

Run python -m pytest -q. GitHub Actions runs regression tests, in which Claude and audio transcription are mocked. A second job builds the Docker image and transcribes samples/fictional_consultation_headache.wav through the real /clinical/transcribe endpoint, with Hugging Face downloads blocked, to prove production transcription works offline. Follow EVALUATION.md for real usability measurements on fictional scenarios.

## Limitations

This is not a clinically validated system or a medical device. Authentication is a local prototype (PBKDF2 hashes, revocable bearer sessions, in-process login throttling), not a complete hospital identity system. Production requires HTTPS, network controls, stronger distributed rate limiting, account administration, record-level permissions, tamper-evident audit, backups, sandboxed malware scanning, attachment authenticity checks and independent clinical/security validation. Older simulated reviews are not evidence of verified identity; reset the database before evaluation. Public code does not grant rights to third-party model weights; confirm licensing and donation terms with the hospital.

# Deployment guide

The app runs anywhere Python + Streamlit does. Two free, low-effort options:

## Option A — Streamlit Community Cloud (recommended, easiest)

1. Push this project to a public (or private) GitHub repo.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app," pick your repo, branch, and set the main file to `app.py`.
4. Under "Advanced settings" → "Secrets," paste:
   ```toml
   ANTHROPIC_API_KEY = "your-key-here"
   OPENAI_API_KEY = "your-key-here"
   ```
   (Both are optional — the app runs in fallback mode without them, but real
   LLM reasoning and real embeddings need the keys.)
5. Click "Deploy." You'll get a public URL like
   `https://your-app-name.streamlit.app` — this is what you put in your
   LinkedIn post and resume.

Note: Community Cloud's filesystem is ephemeral, so `logs/audit_log.jsonl`
and the Chroma DB reset on redeploy. That's fine for a portfolio demo; a
real deployment would point these at a managed database instead.

## Option B — Hugging Face Spaces

1. Create a new Space at https://huggingface.co/new-space, SDK: Streamlit.
2. Push this repo's contents to the Space's git remote (Spaces work like a
   git repo).
3. Add your API keys under Space Settings → "Repository secrets."
4. The Space auto-builds and gives you a public URL in the same format as
   your Space name.

## Before deploying, double check

- [ ] `.gitignore` is in place so you don't commit real API keys or the
      local `logs/audit_log.jsonl` / `data/chroma_db/` (already set up)
- [ ] `requirements.txt` is up to date (already includes everything needed)
- [ ] Remove or anonymize any real patient data if you test with anything
      beyond the sample scenarios — this is a portfolio demo, not a HIPAA-
      compliant system, and should never handle real patient information

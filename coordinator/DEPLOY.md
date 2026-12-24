# Running Coordinator on Google Cloud

It runs as one container on Cloud Run with a Postgres database. These steps were checked against the `gcloud` command's own help, but have not been run end to end yet.

**Cost:** one copy stays on all the time, because it checks the write queue and the mailbox in the background. That is not covered by the free tier. Check the price for your region first.

## 1. Database

Create an empty Postgres database (Neon, Supabase or Cloud SQL) and copy its address. Tables are created on first start.

## 2. Secrets

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
printf %s "postgresql://..." | gcloud secrets create coordinator-db --data-file=-
printf %s "$(openssl rand -hex 32)" | gcloud secrets create coordinator-key --data-file=-
gcloud secrets create coordinator-hubspot --data-file=hubspot-key.txt   # then delete the file
gcloud secrets create coordinator-ai --data-file=ai-key.txt             # then delete the file
```

Let the service read them:

```bash
PROJECT=$(gcloud config get-value project)
NUMBER=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
for s in coordinator-db coordinator-key coordinator-hubspot coordinator-ai; do
  gcloud secrets add-iam-policy-binding $s --member="serviceAccount:$NUMBER-compute@developer.gserviceaccount.com" --role=roles/secretmanager.secretAccessor
done
```

## 3. Deploy

From the `coordinator` folder. Take both AI prices from the provider's price page.

```bash
gcloud run deploy coordinator --source . --region us-east1 --allow-unauthenticated \
  --min-instances 1 --max-instances 1 --no-cpu-throttling \
  --set-secrets "DATABASE_URL=coordinator-db:latest,SECRET_KEY=coordinator-key:latest,HUBSPOT_TOKEN=coordinator-hubspot:latest,ANTHROPIC_API_KEY=coordinator-ai:latest" \
  --set-env-vars "AI_PRICE_IN=...,AI_PRICE_OUT=..."
```

`--allow-unauthenticated` opens the address, not the app: people still sign in, and agents still need their own key.

Then tell the app its own address, which turns on `/mcp`:

```bash
gcloud run services update coordinator --region us-east1 --update-env-vars "APP_URL=https://YOUR-ADDRESS.run.app"
```

## 4. First account

From your own computer, with the same database address in `.env`:

```bash
NEW_PASSWORD="a long passphrase" npm run user:add -- you@example.com "Your Name" admin
```

## Why one copy

The write queue is safe with several copies, and the load test runs two workers. Sign-in and rate limits are counted in memory, and the mailbox check should run once, so keep `--max-instances 1` until those move to the database.

## Traces

Set `OTEL_EXPORTER_OTLP_ENDPOINT` (and `OTEL_EXPORTER_OTLP_HEADERS` if your collector needs a key). Each request, model call, tool call and HubSpot write becomes a span with its time, cost and outcome. No message text or contact details are recorded.

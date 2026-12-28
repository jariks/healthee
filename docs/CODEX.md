# Using your ChatGPT subscription for the AI

Healthee normally pays OpenRouter per question. On **your own server** it can use your
ChatGPT subscription instead, through OpenAI's official Codex command (`codex exec`).

## Before you switch

- **Your health context goes to OpenAI.** Every coach question and nightly briefing sends
  the relevant readings with it, under your ChatGPT account's data settings.
- **It shares your Codex usage limits.** Healthee and your own Codex work draw on the same
  allowance. When it runs out, the AI features stop until it resets; tracking carries on.
- **It is for your own box.** The subscription is one person's, so the server refuses to
  start with it unless `SELF_HOST_UNLOCKED=true`. If other people use your server, use
  OpenRouter, and check OpenAI's terms before sharing a plan.

## Set it up

1. In `infra/.env`:

   ```sh
   LLM_PROVIDER=codex
   SELF_HOST_UNLOCKED=true
   DEFAULT_MODEL=<a fast model from Codex's /model list>
   COACH_MODEL=<a stronger model from the same list>
   ```

   These are Codex's model names, not OpenRouter's `provider/model` ids.
   `OPENROUTER_API_KEY` is ignored while this is set.

2. Run `infra/deploy.sh`. It adds the Codex command to the server image.

3. Sign in once. This prints a link and a code to enter in your browser:

   ```sh
   docker exec -it healthee-api codex login --device-auth
   ```

   If it is refused, allow device-code sign-in in your ChatGPT security settings.

4. Check it: `docker exec healthee-api codex login status`, then ask the coach something.

The sign-in lives in the `healthee-codex` Docker volume and survives deploys. Treat that
volume as a password. Do not copy an `auth.json` in from another machine: the sign-in
renews itself, and two copies end up signing each other out.

To go back, set `LLM_PROVIDER=openrouter` with its key and models, and deploy again. To
remove the sign-in, run `docker exec healthee-api codex logout` first.

## What is different

- The coach's answer appears all at once rather than as a live draft.
- There is no balance to watch. `/readyz` reports `balance: unknown`, and a failed sign-in
  or a spent allowance shows up as `last_error_kind` (`auth` or `rate_limit`).
- The citation checks, safety rules and retry limits are the same. Codex only supplies the
  text; its own abilities to run commands, read files and browse are switched off, and an
  answer that used one is refused (`insights/codex_client.py`).

## If it does not work

| What you see | What to do |
|---|---|
| `CodexSignInError` in the logs | Sign in again (step 3) |
| `CodexUsageLimitError` | Wait for the limit to reset, or switch to OpenRouter |
| "the codex command is not installed" | `LLM_PROVIDER` changed without a rebuild: run `infra/deploy.sh` |
| `codex could not complete the request` | Usually a model name your plan does not offer |

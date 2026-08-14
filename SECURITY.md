# Security Policy

## Supported version

Security fixes are applied to the latest commit on the `main` branch.

## Reporting a vulnerability

Do not open a public issue containing credentials, private media, personal
data, or an exploitable proof of concept. Use GitHub's private vulnerability
reporting feature when it is enabled for the repository owner.

## Secrets and local data

The application reads provider credentials from `.env`. Real `.env` files,
backups, tokens, credential JSON, private keys, raw media, generated outputs,
local model weights, and agent/editor state must never be committed.

The committed `.env.example` contains placeholders only. Copy it to `.env`
locally and add credentials there.

## Safe-publishing checklist

Before pushing:

1. Run `python tools/release_check.py`. It blocks credential-shaped values,
   personal absolute paths, generated media, local model weights, and missing
   installer files.
2. Review `git diff --cached --name-only`.
3. Confirm `.env`, `.env.backup`, `output/`, generated assets, and raw media
   are ignored with `git check-ignore -v`.
4. Scan staged text for provider keys, access tokens, private-key headers,
   personal paths, and email addresses.
5. Verify no media or credential file extensions are tracked.
6. Publish privately first and inspect the remote file tree before considering
   any visibility change.

If a secret reaches Git history, revoke and rotate it before attempting history
cleanup.

# Security

## Report a vulnerability

Please report it privately through a [GitHub security advisory](https://github.com/michael-berardi/jet/security/advisories/new), not a public issue. Include the Jet version (`jet version`), your macOS version, steps to reproduce, and what an attacker could do. Leave out private prompts and model files.

Fixes are made for the latest release.

## Running the server

Jet listens on `127.0.0.1:8080` by default, so other machines cannot connect.

- **There is no authentication.** Jet accepts and ignores API keys. Anyone who can reach the port can use the model.
- **There is no TLS.** The server speaks plain HTTP.
- **Only local web pages can read answers.** Jet sends `Access-Control-Allow-Origin` only to pages from `http://localhost`, `http://127.0.0.1` and `http://[::1]`, on any port. Browsers keep answers from pages of every other origin. CORS does not stop such a page from sending a request, so it could still make the server work. Stop the server when you do not need it.
- **Clients share a prompt cache.** The API never returns another client's prompt. But `cached_tokens` and the time to the first token show whether the start of a prompt was processed recently, so a client can test guesses about what others sent. Do not share one server between people who must not learn this about each other.

Do not expose the port to a network you do not control. For remote use, keep the default host and connect through an SSH tunnel, or put a reverse proxy with TLS and authentication in front.

Requests are limited to 64 KiB of headers and 64 MiB of body, and the server handles at most 128 connections at once. A request can hold up to 4 MiB of prompt text and 8 images of up to 16 megapixels (16,777,216 pixels) each. Images are accepted only as base64 data URLs: Jet never fetches a URL from a request.

Load model files only from sources you trust. GGUF files are complex binary input.

## Verify a release

Every release includes `SHA256SUMS`. The installer checks it and stops on a mismatch. To check a download yourself, put both files in one folder and run:

```sh
shasum -a 256 -c SHA256SUMS --ignore-missing
```

The checksum detects a damaged or altered download. It comes from the same GitHub release as the archive, so it does not protect against a compromised release.

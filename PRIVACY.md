# Privacy

Jet runs models on your Mac. Prompts, images and answers are never sent to us or to anyone else. There is no telemetry, no analytics, no crash reporting, no account and no identifier.

## When it uses the network

**The server you start.** `jet serve` listens on `127.0.0.1`, which only programs on your Mac can reach. If you pass another `--host`, other machines may be able to connect. See [SECURITY.md](SECURITY.md) first.

**One update check.** Jet can ask GitHub whether a newer release exists:

- It is a single anonymous GET request to `https://api.github.com/repos/michael-berardi/jet/releases/latest`.
- Its User-Agent is `jet-update-check`. It contains no version, identifier, usage, model name or machine details. GitHub sees your IP address, as with any request.
- It runs at most once every 24 hours, after a command has finished, and takes 4 seconds at most. `jet serve` never makes it.
- It is off in CI and when Jet is not used from an interactive terminal.

Turn it off by setting this in your shell profile:

```sh
export JET_NO_UPDATE_CHECK=1
```

Running `jet update` yourself always asks GitHub, even with the check turned off. Updates are downloaded from GitHub Releases only when you agree to one, when you run `jet update` without a terminal, or if you have turned automatic updates on. They are off by default. See [docs/updates.md](docs/updates.md).

**The installer.** `install.sh` contacts GitHub to find and download the release you asked for.

Jet never downloads models. You supply the files.

## What is kept

- Prompts, images and answers are held in memory only, and are gone when Jet exits. Jet does not log them. While the server runs, it keeps recent conversation state in memory so that the next turn starts faster.
- The update check keeps its last result in `~/Library/Caches/jet/`, with a log of at most 256 KB if automatic updates are on. Your update choices are in `~/.config/jet/update.conf`.

Programs that connect to Jet have their own privacy practices.

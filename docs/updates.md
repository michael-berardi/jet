<!-- update-contract: v1 -->
# Updates

## Check
`jet` asks GitHub for the latest release of its repository: one anonymous request (User-Agent `jet-update-check`, no id, version or usage data), at most once a day, 4 seconds at most. It happens after `run`, `inspect`, `version` or `help` has finished, never at startup and never in `serve`.

It is silent when stdout or stderr is not a terminal, when `CI` is set, with `JET_NO_UPDATE_CHECK=1`, or with `check=off` in `~/.config/jet/update.conf`. An explicit `jet update` always checks.

A newer stable release is announced on stderr, at most once a day.

## Commands
| Command | Does |
|---|---|
| `jet update` | Shows the new version and notes, asks `Install <new> now? [Y/n]` (no question without a terminal) |
| `jet update --check` | Reports only. Exit 0 current, 10 update available, 1 check failed |
| `jet update --skip` | Hides this version until a newer one |
| `jet update --auto on\|off\|status` | Automatic updates |
| `jet update --rollback` | Restores the previous version |
| `jet --version` | Shows the installed version |

A Homebrew install is updated with `brew upgrade jet`, which `jet update` runs for you.

## Automatic updates
Off by default. Turn on with `jet update --auto on`, or answer `y` after an update. When a check finds a new release, it is installed in the background and used from the next start. The log is `update.log` in the cache folder, 256 KB at most. If an install fails, the current version keeps working, `jet update --check` shows the cause and the notice returns. `--auto off` removes the log.

## Verification
The release's `jet-v<version>-darwin-arm64.tar.gz` is checked against its `SHA256SUMS`. On a mismatch nothing is installed.

## Rollback
`jet` and `jet.metallib` are replaced together, and both old files are kept with the suffix `.previous`. `jet update --rollback` restores them and skips the version you left. They are removed after the new version has completed a `jet run`, or at the first command after 7 days.

## Files
- `~/Library/Caches/jet/` (or `$XDG_CACHE_HOME/jet/`): `update.json`, `update.log`
- `~/.config/jet/update.conf`: `auto_update`, `skipped_version`, `auto_prompted`, `check`

Downloads use a temporary folder that is removed after success or failure.

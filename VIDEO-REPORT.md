# Video reports

Run the command on the computer that owns the movies. The same host stores
the catalog and serves playback. A browser on another computer only needs
the HTTPS address. Reports include full paths, metadata, tags and previews.
Keep both the HTML and the database private.

## First run

Use Python 3.12 or newer and install Sneeze and this plugin into the same
environment. Install FFmpeg and FFprobe as native executables. ExifTool is
optional. From a directory containing the two checkouts, run

```sh
python -m pip install -e ./sneeze -e ./sneeze-plugin-tpn
sne video-report --help
sne video-report --no-serve -o Movies.html ./Movies
```

PowerShell accepts the same commands. Use quotes for paths with spaces,
for example `sne video-report --no-serve -o Trips.html "D:\My Videos"`.
If your shell normally runs FFmpeg through a batch wrapper, configure the
full path to the executable instead.

**Sharing is on by default.** Without `--no-serve`, a new completed scan
registers a shared report and starts or reuses a background server. Set up
HTTPS first. Even if startup fails, the report remains registered for the
next successful start. Use `--unpublish` to withdraw it. When updating an
already shared report, `--no-serve` skips startup and keeps its sharing state.

### Local Linux folders

With Python 3.12+, Sneeze, the plugin, FFmpeg and FFprobe installed, run

```sh
sne vr --no-serve --discovery-jobs 4 --jobs 2 -o "$HOME/Movies.html" /srv/videos
sne vr --no-serve --refresh -o "$HOME/Movies.html"
```

Open the HTML on the scanning host or publish the report to the shared
viewer for other devices. No cloud client or Photos helper is required.
The scanner treats Linux files as local. A remote mount or sync client can
still make network requests as a side effect of reading files.

### Windows with Mamba

Start PowerShell with Mamba initialized and regular Git checkouts in
`C:\src\sneeze` and `C:\src\sneeze-plugin-tpn`. Create the environment and
install the packages once. In each new shell, repeat the `mamba activate`
and `$env:Path` lines before running Sneeze.

```powershell
mamba create -p C:\src\.envs\sneeze-video-report -c conda-forge python=3.12 pip mamba
mamba activate C:\src\.envs\sneeze-video-report
pip install -e C:\src\sneeze -e C:\src\sneeze-plugin-tpn ffmpeg-binaries==1.1.0
$env:Path = "$env:CONDA_PREFIX\Lib\site-packages\ffmpeg\binaries\bin;$env:Path"
ffmpeg -version
ffprobe -version
sne video-report --help
```

Check that both programs print their versions and Sneeze lists the report
options. To try a private scan, substitute your own folder in
`sne video-report --no-serve "D:\My Videos"`.

## Scan progress and concurrency

A folder or file argument starts a new scan. Omit `--serve` when passing
inputs. With no action flag, a new scan starts or reuses the shared viewer.
For a private scan with explicit concurrency settings, run

```powershell
sne video-report --no-serve --discovery-jobs 4 --jobs 2 "D:\My Videos"
```

Discovery counts folders, files and unique candidates while it walks the
tree. It shows elapsed time without a percentage because the total is
unknown. After discovery and any download prompt, the processing bar shows
completed work and a percentage. Redirecting output gives plain log lines.

- `--discovery-jobs` sets the maximum number of directory and metadata
  worker processes. It defaults to 4. Large folders are split into batches.
  Use 1 to avoid worker startup for small or fast local scans.
- `--download-jobs` limits simultaneous approved OneDrive, iCloud Drive and
  Apple Photos downloads across the scan. It defaults to 2. Set it to 1
  for serial transfers. This option does not authorize downloads.
- `--jobs` sets concurrent media processing jobs, including thumbnails and
  checksums. It defaults to 2. All three limits accept 1 through 32. Start
  small on spinning disks and shared storage to limit contention.
- To change any limit after an interruption, use the same flags with
  `--resume -o Movies.html`. Omit input folders when resuming or refreshing.

## Browse and play

Open the HTML directly for previews and ordinary file playback on the
scanning computer. Some browsers restrict local file access. For remote
playback, Apple Photos, or a blocked local file, open the served report.

- Choose System, Light or Dark at the top of a report or the shared report
  picker. System follows the device's current appearance. The browser saves
  an override when storage is available.
- Open **Filters** and choose a folder to include its videos and subfolders.
  Only the next level appears. Use the path above the list to go back or
  **All folders** to start over. Folder counts are totals before filtering.
  **This folder only** excludes subfolders when both kinds of videos exist.
  Large lists have their own search box for the current level.
- For upscaling candidates, choose **Resolution → At most → 720p**.
  Select **Landscape** if you want horizontal clips. **Is** matches a single
  resolution and **At least** includes higher resolutions. Rotated clips
  use their displayed orientation. A standard short edge takes priority, so
  2560 × 1080 counts as 1080p. Widescreen crops such as 1920 × 800 also
  appear under 1080p. 4K includes UHD and DCI 2160p. Unknown sizes have
  their own option and never match a range.
- **Done** closes the panel. Remove an individual filter above the table or
  choose **Reset filters** to keep just the text search. Set **Rows** below
  the table to show up to 1,000 matches per page.
- On desktop, drag the right edge of Filename to resize it. Double-click
  the divider to fit the longest matching filename across all pages. With
  the divider focused, use Left and Right to resize, End to fit or Home to
  reset. The table scrolls horizontally as needed.
- Hover or focus a thumbnail to see sampled frames. Use Details for the
  player, individual stream metadata and original tags. On touchscreens
  use the preview buttons in Details.
- Choose columns or sort by a hidden field. Each data header sorts both
  ways. Numbers use their underlying units. Unknown values come last.
  Sorting applies to all search and filter matches before pagination.
- Select a frame to cue a time, then press Play. Previous, Next and the
  arrow keys follow the current result order across pages. Escape returns
  to the last selected row. Player controls retain their own shortcuts.
- If the browser cannot decode a video, copy its served link into an
  external player such as VLC. Local reports can also show a file path.
  There is no automatic codec conversion. Rendering an edit in Photos
  may still require an export.

## Keep a report current

Each new scan gets a distinct name unless you supply `-o`. The command
refuses to overwrite an existing pair during creation. Pass multiple
files or folders in one command to combine them. Directories are recursive.
The scanner skips Finder metadata files with names starting in `._`,
including explicit inputs and `--probe-all` scans. To hide old entries
without probing the movies, use `--render -o Movies.html` or
`--publish -o Movies.html`. Cached metadata and previews stay in SQLite.
The scanner leaves files on disk untouched. It checks the logical filename
of iCloud placeholders, so a movie named `_draft.mov` is still included.
Directory links and Photos package internals are skipped.

| Command | Result |
| --- | --- |
| `sne video-report ./Movies ./Trips` | Make a new report and print its paths and URLs. |
| `sne video-report --amend -o Movies.html ./Trips ./clip.mp4` | Check only the supplied sources and add them to Movies. |
| `sne video-report --refresh -o Movies.html` | Revisit all saved sources and reuse unchanged work. |
| `sne video-report --refresh --force -o Movies.html` | Recompute accessible media subject to the download policy. |
| `sne video-report --resume -o Movies.html` | Continue an interrupted scan and reassess cloud consent. |
| `sne video-report --render -o Movies.html` | Regenerate HTML from SQLite without rereading movies. |
| `sne video-report --forget -o Movies.html` | Unregister a report without deleting files, even if the drive is offline. |
| `sne video-report --prune-missing -o Movies.html` | Recheck missing paths and confirm before removing their catalog entries. |
| `sne video-report` | List reports, sharing state and server status. |

The database tracks source membership and completed files. A refresh
checks file identity, size, modification time and the extraction recipe.
Use force after changes that preserve these attributes. The first scan
reads each selected video in full for MD5. Equal sizes and MD5 values
suggest duplicates or a possible move. They never cause source deletion.
If a changed file fails inspection or its download is skipped, the report
can retain cached previews but leaves the new checksum unknown.

Missing files keep their last metadata and previews. Pruning requires a
successful check of the same parent directory on the same volume. A
disconnected drive or a replacement directory leaves the entry unavailable.
For older catalogs, refresh with the original drive mounted to record
parent identities for files still present. Entries without a recorded
parent identity remain protected from pruning.

Keep the HTML and its sibling SQLite file together under their original
names, including the HTML extension. Back up both while the scanner is
idle. If HTML is lost or damaged, use `--render`. If a scan
stopped between writing the HTML and publishing the database revision,
use `--resume`. The server reads the last committed revision. If the
database is lost, restore it from backup or scan again into a new pair.
The standalone snapshot cannot authorize the server to read paths.
A schema mismatch stops writes. Preserve a backup before any migration.

To move a pair, keep both filenames, run `--forget -o OLD/Movies.html`
for the old path and `--render -o NEW/Movies.html` for the new one. This
registers it privately. Use `--publish` to share it again. Refresh skips
roots whose type changed, such as a file replaced by a folder.
Use `--amend` with that source to explicitly accept the change.

## Cloud files

Discovery checks OneDrive and supported iCloud placeholders before
reading video bytes. The default `--cloud ask` collects one decision
for the scan. Unknown sizes are counted separately. Declining or running
without a terminal keeps deferred entries with available metadata.
For Apple Photos, the prompt counts the edit and original separately.
Declining still lets the scanner inspect a locally available version.
Approval covers only versions that needed a download at discovery. If a
local version becomes cloud-only mid-scan, use `--refresh` to retry.
Use `--cloud skip` to suppress downloads or `--cloud download` to allow
them explicitly for that invocation. Ctrl+C cancels queued work. A provider
may finish a transfer already in progress or retain downloaded bytes.
The scanner never pins, unpins or forces eviction.

For an unattended OneDrive scan, keep the output outside the synced folder.
Make sure the disk has room for downloaded videos. Use the second command
only after an interruption. Repeat the download permission when resuming.

```powershell
$out = "$HOME\Personal-OneDrive.html"
sne vr --no-serve --cloud download --discovery-jobs 4 --download-jobs 3 --jobs 2 -o $out "$HOME\OneDrive"
sne vr --no-serve --resume --cloud download --discovery-jobs 4 --download-jobs 3 --jobs 2 -o $out
```

Transfers can overlap checksums and preview generation. Providers may
throttle transfers. Use `--probe-all` only if you also want to examine
unrecognized file types, which can download unrelated files.

OneDrive and iCloud Drive have a five-minute timeout per file. If large
files time out on a busy link, try `--download-jobs 1`. On a completed scan,
use `--refresh --cloud download --download-jobs 1` with the existing output
path to retry failed transfers and reuse unchanged results.

Windows uses Cloud Files state and hydration where supported. On macOS
the scanner guards dataless files and checks iCloud availability. Some
providers require a manual local download and refresh. Linux mounts and
unknown sync software may transfer bytes during reads. Directory enumeration
can contact a provider. An optimized Windows Photos copy has the checksum
of the bytes actually read.

**Playback can download media independently of scanning.** Cloud
availability in a snapshot is last-known information. Play, or opening
a stream URL in another player, can start a transfer without another prompt.
Copying a URL and browsing cached frames do not request movie content.

## Native Apple Photos

On macOS, install the Xcode command line tools. Run under the account
with the System Photo Library. The first build compiles and signs a local
Swift helper. If the Mac needs a permission dialog, run the authorization
command in its local graphical login session.

```sh
python -m sneeze.tpn.video_report.photos build
python -m sneeze.tpn.video_report.photos status
python -m sneeze.tpn.video_report.photos authorize
sne video-report --photos -o Library.html
sne video-report --amend -o Movies.html --photos
```

The helper requests PhotoKit library access, reads visible authorized
videos, and does not edit the library. Check System Settings → Privacy
& Security → Photos if access is denied. A local login may be necessary
for library access even when scanning over SSH.

The current edit determines the default duration, previews and playback.
Use Original to inspect the entire recording, including trimmed footage.
The labeled original MD5 comes from the original video resource. An
unavailable edit never silently switches to the original. Both versions
play only through the Mac server. The scanner reserves space for known
export sizes and waits for other temporary exports to be removed when
needed. Photos may not report the size of a remote version in advance,
so leave room for simultaneous downloads and processing. The viewer reuses
exports for seeks and releases them after idle time. The server rechecks
access. Refresh saved HTML after a permission or visibility change.
Copies of older standalone snapshots can still contain cached images.

## Configure HTTPS

The default listener is `0.0.0.0:443` on all IPv4 interfaces, without
viewer authentication or subnet restrictions. **Anyone with network
access to the listener can see published reports and stream their
videos**, including original Photos versions and cloud downloads.
Use a trusted network and control reachability with the host firewall.
Do not expose this service to the internet.

Set up a local DNS alias and a trusted certificate covering that name.
Store configuration outside the repository. The default file is
`~/.config/sneeze/video-report.toml` or `video-report.toml` in
`SNEEZE_CONF_DIR`. A private example follows.

```toml
public_host = "viewer.example.test"
host = "0.0.0.0"
port = 443
tls = true
cert = "~/example/chain.pem"
key = "~/example/server.key"
cloud = "ask"
jobs = 2
discovery_jobs = 4
download_jobs = 2
probe_all = false
ffprobe = "ffprobe"
ffmpeg = "ffmpeg"
exiftool = "auto"
```

CLI flags override environment variables, then TOML, then defaults.
Use `--config` or `SNE_VIDEO_REPORT_CONFIG` to select another file.
For each key, replace underscores with hyphens for its CLI flag or
prefix its uppercase name with `SNE_VIDEO_REPORT_` in the environment.
For example, set `SNE_VIDEO_REPORT_PORT=8443` or pass `--port 8443`.

- `reports_dir` defaults to `SNEEZE_DATA_DIR/video-report/reports`.
  The host index is in the sibling directory above reports. Use the
  same account, data and run directories for lifecycle commands.
- `jobs` accepts 1–32. `--probe-all` tries unfamiliar file types too.
  `--no-probe-all` overrides a configured true setting. A normal refresh
  still revisits indexed movies with unfamiliar extensions.
- `exiftool` accepts `auto`, `off`, or a path. Use explicit native paths
  when SSH sessions have a different PATH.
- A fresh start prompts for an encrypted key unless you provide a
  passphrase file. Reusing a running server requires no unlock.
- A busy port, permission denial or invalid certificate leaves reports
  intact. Choose another explicit port or arrange local service binding.
  Avoid running the scanner as an administrator. For local testing only,
  use `--no-tls --host 127.0.0.1 --public-host 127.0.0.1 --port 8765`.

### Start with a passphrase file

For unattended startup, pass a file path to the command that starts the
viewer. A new scan, `--publish`, `--serve` and `--restart` all accept it.

```powershell
sne vr --serve --tls-passphrase-file "$HOME\.config\sneeze\viewer.pass"
```

Alternatively, set `tls_passphrase_file = "~/.config/sneeze/viewer.pass"`
in the private TOML file or set `SNE_VIDEO_REPORT_TLS_PASSPHRASE_FILE`.
Only supply the path. Use an absolute path or `~` to avoid depending on
the working directory. A plain file holds the passphrase on a
single line. Use UTF-8 or UTF-16 with a byte order mark. A final newline
is optional. Leading and trailing spaces are significant.

The viewer also accepts these protected formats.

- An ASCII-armored OpenPGP message containing the single line. Install
  GnuPG and make sure the current user's GPG agent can decrypt the file
  noninteractively. A locked agent fails without opening a prompt.
- On Windows, a `.dpapi` file created with PowerShell's
  `ConvertFrom-SecureString` under the same account on the same computer.
  Use the default protection without an explicit AES key.

```powershell
$path = Join-Path $HOME '.config\sneeze\viewer.dpapi'
New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
Read-Host 'TLS key passphrase' -AsSecureString |
    ConvertFrom-SecureString | Set-Content -Encoding ascii $path
sne vr --serve --tls-passphrase-file $path
```

Keep the file outside scan folders and source control. Restrict access
to your account. Anyone who can read both this file and the encrypted
private key can unlock the key. The controller reads it only when the
key needs unlocking. An unreadable or invalid file stops startup.

## Manage the shared server

```sh
sne video-report --publish -o Movies.html
sne video-report --serve
sne video-report --status
sne video-report --restart
sne video-report --unpublish -o Movies.html
sne video-report --stop
```

If publishing stops because the viewer has incompatible settings, restart
it first. Repeat any custom host, port, TLS and configuration flags on
both commands. Run these as separate commands.

```sh
sne vr --restart
sne vr --publish -o Movies.html
```

Retry an interrupted publication with the same `--publish` command. It
reuses cached data. To finish without newly sharing the report, use
`--resume --no-serve` with the output path. For a real interrupted scan,
first run `--resume -o Movies.html`
with the intended cloud policy. If publication succeeded and only server
startup failed, use `sne vr --serve`.

The picker is at the root URL. Each published report has its own
`/reports/<id>/` URL. New reports appear without a restart. A stale
media URL can fail after a file changes. Reopen the current report.
Use the registered HTML path to unpublish even during a scan or while
the drive is offline. Withdrawal blocks new requests and survives
refreshes and restarts. Saved copies and bytes already delivered remain
available to their recipients.

The private server index records hashes of published metadata and video
entries. The server rejects changed or unverified records. After upgrading
from a version that predates these hashes, check the report and run
`sne video-report --publish -o Movies.html` to publish it again.

The background process survives terminal closure on supported hosts.
After a reboot, start it with `--serve` or scan again. If system login
policies terminate detached jobs, use an appropriate user service.
Restart after changing the listener, key, certificate or executable paths.
After upgrading an older running viewer, use `sne vr --restart` before
publishing so the viewer understands hidden Finder entries.

## Development checks

Run the Python tests in `tests/test_video_report*.py` and Ruff.
The Node browser checks use Playwright and the benchmark also needs
FFmpeg and OpenSSL. Set `VIDEO_REPORT_BROWSER=msedge` for installed Edge.
Run `node --test tests/video_report_browser.cjs tests/video_report_filters.cjs tests/video_report_theme.cjs` and
`node tests/video_report_benchmark.cjs`. Use disposable test data.
The browser benchmark measures synthetic snapshots. Initial scan time
also depends on codecs, disk throughput, movie length and cloud transfers.

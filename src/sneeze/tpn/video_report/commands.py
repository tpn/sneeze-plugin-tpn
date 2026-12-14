"""The Sneeze entry point. Leave media and platform imports lazy."""

import sqlite3

from sneeze.command import CommandError
from sneeze.commandinvariant import InvariantAwareCommand
from sneeze.invariant import BoolInvariant, StringInvariant


class VideoReport(InvariantAwareCommand):
    """Catalog videos in a searchable HTML report with frame previews."""

    _usage_ = "%prog [options] [FILE_OR_DIRECTORY ...]"
    _description_ = (
        'Start a new scan with sne video-report "PATH". '
        "Each scan creates a standalone report and SQLite catalog. "
        "A shared HTTPS picker starts after publication unless --no-serve "
        "is set. With no inputs, list registered reports and server status."
    )
    _vargc_ = True
    _conf_ = False
    _log_level_ = False

    class OutputArg(StringInvariant):
        _arg = "-o/--output"
        _help = "Name or select a report by its HTML path."
        _mandatory = False

    class AmendArg(BoolInvariant):
        _arg = "--amend"
        _help = "Add or recheck the specified sources only."
        _mandatory = False

    class RefreshArg(BoolInvariant):
        _arg = "--refresh"
        _help = "Recheck all saved sources, reusing unchanged files."
        _mandatory = False

    class ForceArg(BoolInvariant):
        _arg = "--force"
        _help = "Recompute accessible media during --refresh."
        _mandatory = False

    class ResumeArg(BoolInvariant):
        _arg = "--resume"
        _help = "Continue a previously interrupted scan."
        _mandatory = False

    class RenderArg(BoolInvariant):
        _arg = "--render"
        _help = "Regenerate HTML from SQLite without scanning media."
        _mandatory = False

    class PruneMissingArg(BoolInvariant):
        _arg = "--prune-missing"
        _help = "Confirm removal of verified missing entries."
        _mandatory = False

    class PhotosArg(BoolInvariant):
        _arg = "--photos"
        _help = "Include the macOS System Photo Library."
        _mandatory = False

    class ProbeAllArg(BoolInvariant):
        _arg = "--probe-all"
        _help = "Check unfamiliar file extensions for video."
        _mandatory = False

    class NoProbeAllArg(BoolInvariant):
        _arg = "--no-probe-all"
        _help = "Disable probing of unfamiliar extensions."
        _mandatory = False

    class CloudArg(StringInvariant):
        _arg = "--cloud"
        _help = "Cloud content policy: ask (default), skip, download."
        _mandatory = False

    class JobsArg(StringInvariant):
        _arg = "-j/--jobs"
        _metavar = "N"
        _help = "Concurrent media processing jobs (1-32, default 2)."
        _mandatory = False

    class DiscoveryJobsArg(StringInvariant):
        _arg = "--discovery-jobs"
        _metavar = "N"
        _help = "Processes for folder traversal (1-32, default 4)."
        _mandatory = False

    class DownloadJobsArg(StringInvariant):
        _arg = "--download-jobs"
        _metavar = "N"
        _help = "Concurrent approved cloud downloads (1-32, default 2)."
        _mandatory = False

    class PublishArg(BoolInvariant):
        _arg = "--publish"
        _help = "Make the selected report available on the server."
        _mandatory = False

    class UnpublishArg(BoolInvariant):
        _arg = "--unpublish"
        _help = "Withdraw a report without deleting its files."
        _mandatory = False

    class ForgetArg(BoolInvariant):
        _arg = "--forget"
        _help = "Remove the registration at -o OLD.html and keep both files."
        _mandatory = False

    class ServeArg(BoolInvariant):
        _arg = "--serve"
        _help = "Start or reuse the shared background server."
        _mandatory = False

    class NoServeArg(BoolInvariant):
        _arg = "--no-serve"
        _help = "Skip startup and keep new reports local."
        _mandatory = False

    class StatusArg(BoolInvariant):
        _arg = "--status"
        _help = "Check server status."
        _mandatory = False

    class StopArg(BoolInvariant):
        _arg = "--stop"
        _help = "Stop the shared server."
        _mandatory = False

    class RestartArg(BoolInvariant):
        _arg = "--restart"
        _help = "Restart the server with current settings."
        _mandatory = False

    class HostArg(StringInvariant):
        _arg = "--host"
        _help = "Bind address (default all IPv4 interfaces)."
        _mandatory = False

    class PublicHostArg(StringInvariant):
        _arg = "--public-host"
        _help = "DNS name to use in viewer links."
        _mandatory = False

    class PortArg(StringInvariant):
        _arg = "--port"
        _help = "Server port (default 443)."
        _mandatory = False

    class TlsArg(BoolInvariant):
        _arg = "--tls"
        _help = "Serve HTTPS (default)."
        _mandatory = False

    class NoTlsArg(BoolInvariant):
        _arg = "--no-tls"
        _help = "Explicit loopback HTTP for development only."
        _mandatory = False

    class CertArg(StringInvariant):
        _arg = "--cert"
        _help = "Path to the PEM certificate chain."
        _mandatory = False

    class KeyArg(StringInvariant):
        _arg = "--key"
        _help = "Path to the PEM private key."
        _mandatory = False

    class TlsPassphraseFileArg(StringInvariant):
        _arg = "--tls-passphrase-file"
        _help = "Read the TLS key passphrase from a single-line file."
        _mandatory = False

    class ReportsDirArg(StringInvariant):
        _arg = "--reports-dir"
        _help = "Parent folder for new reports with generated names."
        _mandatory = False

    class FfmpegArg(StringInvariant):
        _arg = "--ffmpeg"
        _help = "FFmpeg executable."
        _mandatory = False

    class FfprobeArg(StringInvariant):
        _arg = "--ffprobe"
        _help = "FFprobe executable."
        _mandatory = False

    class ExiftoolArg(StringInvariant):
        _arg = "--exiftool"
        _help = "ExifTool executable, auto or off."
        _mandatory = False

    class ConfigArg(StringInvariant):
        _arg = "--config"
        _help = "Local video-report TOML file."
        _mandatory = False

    def run(self):
        from .report import execute

        try:
            execute(self.args, self.options, self.ostream, self.estream)
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
            raise CommandError(str(exc)) from exc

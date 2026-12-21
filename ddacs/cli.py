"""
DDACS dataset CLI for downloading data from DaRUS.

Provides commands to view dataset information and download files from the
DDACS (Deep Drawing and Cutting Simulations) dataset hosted on DaRUS.

Usage:
    ddacs info                              # Show dataset info and versions
    ddacs info --files                      # List the files, as accepted by download --files
    ddacs download                          # Download published files; zips stay zipped
    ddacs download --small                  # Download the small sample bundle
    ddacs download --files a.zip            # Download specific files
    ddacs download --skip-existing          # Skip files that are already downloaded
    ddacs download --extract                # Also extract zips into their directory
    ddacs download --extract --remove-zip   # Extract and delete the zip afterwards
    ddacs download --quiet                  # No output/progress; implies --yes

Zip files are kept by default so they remain readable in place via mlcroissant
(the Croissant manifest references zip members directly).
"""

__version__ = "3.3.0"

import argparse
import hashlib
import os
import re
import zipfile

import requests
from humanfriendly import format_size
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.prompt import Confirm
from rich.table import Table

from .spec import DDACS_SPEC, DatasetSpec

DARUS_BASE_URL = DDACS_SPEC.darus_base_url
DATASET_DOI = DDACS_SPEC.dataset_doi
DEFAULT_DATA_DIR = DDACS_SPEC.default_data_dir
DEFAULT_VERSION = DDACS_SPEC.default_version
SMALL_TEST_FILES = list(DDACS_SPEC.small_test_files)

console = Console()
# Errors go to stderr so they remain visible even when --quiet silences the
# main console (console.quiet).
err_console = Console(stderr=True)


def _dataset_title(version_data: dict) -> str:
    """Extract the dataset title from a DaRUS version metadata response."""
    fields = version_data.get("metadataBlocks", {}).get("citation", {}).get("fields", [])
    for f in fields:
        if f.get("typeName") == "title":
            return f.get("value", "")
    return ""


def _api_get(endpoint: str, headers: dict[str, str], spec: DatasetSpec = DDACS_SPEC) -> dict | None:
    """
    Make GET request to DaRUS API.

    Args:
        endpoint: API endpoint path (without base URL).
        headers: HTTP headers including optional API token.

    Returns:
        Response data dict if successful, None on error.
    """
    try:
        r = requests.get(f"{spec.darus_base_url}/api/{endpoint}", headers=headers)
        r.raise_for_status()
        return r.json()["data"]
    except Exception as e:
        err_console.print(f"[red]API Error:[/red] {e}")
        return None


def _get_version_files(
    version: str, headers: dict[str, str], spec: DatasetSpec = DDACS_SPEC
) -> set[str]:
    """
    Fetch filenames for a specific dataset version.

    Args:
        version: Dataset version string (e.g., "2.0").
        headers: HTTP headers for API authentication.

    Returns:
        Set of filenames in the specified version.
    """
    data = _api_get(
        f"datasets/:persistentId/versions/{version}?persistentId={spec.dataset_doi}", headers, spec
    )
    if data:
        return {f["dataFile"]["filename"] for f in data.get("files", [])}
    return set()


def _get_file_info(file_meta: dict, original: bool = True) -> tuple[str, int]:
    """
    Extract filename and size from DaRUS file metadata.

    Args:
        file_meta: File metadata dict from DaRUS API.
        original: If True, prefer original filename over transformed.

    Returns:
        Tuple of (filename, file_size_bytes).
    """
    df = file_meta["dataFile"]
    if original and "originalFileName" in df:
        return df["originalFileName"], df.get("originalFileSize", df["filesize"])
    return df["filename"], df["filesize"]


def _md5(path: str, on_chunk=None) -> str:
    """MD5 of a local file, read in chunks; ``on_chunk`` gets the size of each chunk."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
            if on_chunk:
                on_chunk(len(chunk))
    return digest.hexdigest()


def _already_downloaded(files: list[dict], out: str, quiet: bool = False) -> list[dict]:
    """
    Return the files whose copy in ``out`` is the file DaRUS lists.

    A local file counts only if both its size and its MD5 checksum match the
    DaRUS metadata, so a partial or outdated copy is downloaded again. Files
    without an MD5 in the metadata cannot be verified and are never returned.

    Args:
        files: File metadata dicts from the DaRUS API.
        out: Output directory of the download.
        quiet: Disable the progress display.
    """
    candidates = []
    for f in files:
        name, size = _get_file_info(f)
        path = os.path.join(out, f.get("directoryLabel", ""), name)
        md5 = f["dataFile"].get("md5")
        if md5 and os.path.isfile(path) and os.path.getsize(path) == size:
            candidates.append((f, path, size, md5))
    if not candidates:
        return []

    verified = []
    console.print()
    console.print("Checking local files against the DaRUS checksums ...")
    with Progress(
        TextColumn("[bold blue]{task.fields[filename]}", justify="right"),
        BarColumn(bar_width=40),
        "[progress.percentage]{task.percentage:>3.1f}%",
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=quiet,
    ) as progress:
        for f, path, size, md5 in candidates:
            task = progress.add_task("verify", filename=os.path.basename(path)[:30], total=size)
            if _md5(path, lambda n: progress.update(task, advance=n)) == md5:
                verified.append(f)
    return verified


def _compute_changes(current_files: set[str], previous_files: set[str]) -> list[str]:
    """
    Compute file changes between two dataset versions.

    Args:
        current_files: Set of filenames in current version.
        previous_files: Set of filenames in previous version.

    Returns:
        List of change descriptions with Rich markup for display.
    """
    added = current_files - previous_files
    removed = previous_files - current_files

    changes = []
    for f in sorted(added):
        changes.append(f"[green]+ {f}[/green]")
    for f in sorted(removed):
        changes.append(f"[red]- {f}[/red]")

    return changes if changes else ["no changes"]


def _natural_key(name: str) -> list:
    """Sort key that orders ``9_1.zip`` before ``10_1.zip``."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _list_files(version: str, headers: dict[str, str], spec: DatasetSpec = DDACS_SPEC) -> None:
    """
    Print the files of one dataset version, by the names ``download --files`` accepts.

    A terminal gets a table with size and description. When the output is piped or
    redirected, only the names are printed, one per line.

    Args:
        version: Dataset version string (e.g., "3.0").
        headers: HTTP headers for API authentication.
    """
    endpoint = f"datasets/:persistentId/versions/{version}?persistentId={spec.dataset_doi}"
    if not console.is_terminal:
        data = _api_get(endpoint, headers, spec)
    else:
        with console.status("[bold blue]Fetching file list..."):
            data = _api_get(endpoint, headers, spec)
    if not data:
        return
    files = sorted(data.get("files", []), key=lambda f: _natural_key(_get_file_info(f)[0]))

    if not console.is_terminal:
        for f in files:
            print(_get_file_info(f)[0])
        return

    version_str = f"{data.get('versionNumber', '?')}.{data.get('versionMinorNumber', '0')}"
    table = Table(title=f"Files in version {version_str}", header_style="bold cyan")
    table.add_column("Filename", no_wrap=True)
    table.add_column("Size", justify="right", style="green", no_wrap=True)
    table.add_column("Description", max_width=60)
    total_bytes = 0
    for f in files:
        name, size = _get_file_info(f)
        total_bytes += size
        table.add_row(name, format_size(size), f.get("description", "No description"))

    console.print()
    console.print(table)
    console.print()
    console.print(f"{len(files)} files, {format_size(total_bytes)} in total.")
    console.print(f"Download a selection with '{spec.prog} download --files NAME [NAME ...]'.")


def cmd_info(args: argparse.Namespace, spec: DatasetSpec = DDACS_SPEC) -> None:
    """
    Display dataset information and available versions, or the files of one version.

    Args:
        args: Parsed command-line arguments containing optional token and the
              optional version given to ``--files``.
    """
    headers = {"X-Dataverse-key": args.token} if args.token else {}

    if files_version := getattr(args, "files", None):
        _list_files(files_version, headers, spec)
        return

    with console.status("[bold blue]Fetching dataset information..."):
        versions = _api_get(
            f"datasets/:persistentId/versions?persistentId={spec.dataset_doi}", headers, spec
        )
        if not versions:
            return

    dataset_url = f"{spec.darus_base_url}/dataset.xhtml?persistentId={spec.dataset_doi}"
    latest = versions[0] if versions else {}
    license_name = latest.get("license", {}).get("name", "Unknown")

    info = (
        f"[bold]URL:[/bold] [link={dataset_url}]{dataset_url}[/link]\n"
        f"[bold]Persistent ID:[/bold] {spec.dataset_doi}\n"
        f"[bold]Authors:[/bold] Sebastian Baum, Pascal Heinzelmann\n"
        f"[bold]License:[/bold] {license_name}"
    )
    console.print()
    console.print(Panel(info, title=_dataset_title(latest), border_style="cyan"))

    version_files = {}
    with console.status("[bold blue]Fetching version details..."):
        for v in versions:
            ver_num = v.get("versionNumber", "?")
            ver_minor = v.get("versionMinorNumber", "0")
            ver_str = f"{ver_num}.{ver_minor}"
            if "files" in v:
                version_files[ver_str] = {f["dataFile"]["filename"] for f in v.get("files", [])}
            else:
                version_files[ver_str] = _get_version_files(ver_str, headers)

    table = Table(
        title="Available Versions", show_header=True, header_style="bold cyan", show_lines=True
    )
    table.add_column("Version", style="white")
    table.add_column("State", style="yellow")
    table.add_column("Release Date", style="green")
    table.add_column("Files", justify="right")
    table.add_column("Changes", max_width=40)
    table.add_column("Notes", max_width=40)

    version_list = list(version_files.keys())
    for i, v in enumerate(versions):
        version_num = f"{v.get('versionNumber', '?')}.{v.get('versionMinorNumber', '0')}"
        state = v.get("versionState", "Unknown")
        release_date = v.get("releaseTime", v.get("createTime", "Unknown"))
        if release_date and release_date != "Unknown":
            release_date = release_date[:10]

        file_count = v.get("fileCount", len(v.get("files", [])))
        version_note = v.get("versionNote", "-")

        if state == "RELEASED":
            state_str = "[green]Released[/green]"
        elif state == "DRAFT":
            state_str = "[yellow]Draft[/yellow]"
        else:
            state_str = state

        if i < len(version_list) - 1:
            current_files = version_files.get(version_num, set())
            previous_files = version_files.get(version_list[i + 1], set())
            changes = _compute_changes(current_files, previous_files)
        else:
            changes = ["initial release"]

        table.add_row(
            version_num, state_str, release_date, str(file_count), "\n".join(changes), version_note
        )

    console.print()
    console.print(table)
    console.print()
    console.print(
        f"Use '{spec.prog} download <version>' to download a specific version of the dataset."
    )


def cmd_download(args: argparse.Namespace, spec: DatasetSpec = DDACS_SPEC) -> None:
    """
    Download dataset files from DaRUS repository.

    Handles file selection, download with progress display, and optional
    extraction of zip archives.

    Args:
        args: Parsed command-line arguments containing version, output path,
              and download options (files, small, skip_existing, extract,
              remove_zip, yes, quiet).
    """
    # --quiet silences all decorative output and progress bars and implies
    # --yes so the download runs unattended (errors still go to stderr).
    if args.quiet:
        args.yes = True
    console.quiet = args.quiet

    headers = {"X-Dataverse-key": args.token} if args.token else {}

    with console.status("[bold blue]Fetching dataset metadata..."):
        data = _api_get(
            f"datasets/:persistentId/versions/{args.version}?persistentId={spec.dataset_doi}",
            headers,
            spec,
        )
        if not data:
            return
        all_files = data["files"]

    version_number = data.get("versionNumber", "?")
    version_minor = data.get("versionMinorNumber", "0")
    version_state = data.get("versionState", "")
    last_update = data.get("lastUpdateTime", "Unknown")[:10]
    license_name = data.get("license", {}).get("name", "Unknown")
    dataset_url = f"{spec.darus_base_url}/dataset.xhtml?persistentId={spec.dataset_doi}"

    version_str = f"{version_number}.{version_minor}"
    if version_state == "DRAFT":
        version_str += " [yellow](Draft)[/yellow]"

    dataset_info = (
        f"[bold]URL:[/bold] [link={dataset_url}]{dataset_url}[/link]\n"
        f"[bold]Persistent ID:[/bold] {spec.dataset_doi}\n"
        f"[bold]Version:[/bold] {version_str}\n"
        f"[bold]Last Update:[/bold] {last_update}\n"
        f"[bold]License:[/bold] {license_name}"
    )
    console.print()
    console.print(Panel(dataset_info, title=_dataset_title(data), border_style="cyan"))

    original = True  # Always download original format

    # Determine which files to download
    if args.files:
        # User specified specific files
        selected_files = [
            f
            for f in all_files
            if _get_file_info(f, original)[0] in args.files
            or f["dataFile"]["filename"] in args.files
        ]
    elif args.small:
        # Download small test set for demos/testing
        selected_files = [
            f
            for f in all_files
            if _get_file_info(f, original)[0] in spec.small_test_files
            or f["dataFile"]["filename"] in spec.small_test_files
        ]
    else:
        # Default: download all files
        selected_files = all_files

    if not selected_files:
        console.print("[yellow]No files found matching criteria.[/yellow]")
        return

    selected_files.sort(key=lambda f: f["dataFile"]["filesize"])

    # --skip-existing: leave out every file whose local copy is verified.
    skipped = []
    if getattr(args, "skip_existing", False):
        skipped = _already_downloaded(selected_files, args.out, quiet=args.quiet)
    if skipped:
        skipped_ids = {f["dataFile"]["id"] for f in skipped}
        selected_files = [f for f in selected_files if f["dataFile"]["id"] not in skipped_ids]
        skipped_bytes = sum(_get_file_info(f, original)[1] for f in skipped)
        console.print(
            f"[green]Already downloaded:[/green] {len(skipped)} file(s), "
            f"{format_size(skipped_bytes)} (size and checksum match, skipped)"
        )
        if not selected_files:
            console.print()
            console.print(
                Panel(
                    "[green]All selected files are already downloaded.[/green]",
                    title="Nothing to download",
                    border_style="green",
                )
            )
            return

    table = Table(title="Files to Download", header_style="bold cyan")
    table.add_column("Filename", max_width=40)
    table.add_column("Size", justify="right", style="green")
    table.add_column("Description", max_width=50)

    total_bytes = 0
    for f in selected_files:
        name, size = _get_file_info(f, original)
        desc = f.get("description", "No description")
        total_bytes += size
        table.add_row(name, format_size(size), desc)

    console.print()
    console.print(table)

    summary = (
        f"[bold]Files:[/bold] {len(selected_files)}\n"
        f"[bold]Total size:[/bold] {format_size(total_bytes)}\n"
        f"[bold]Destination:[/bold] {os.path.abspath(args.out)}"
    )
    console.print()
    console.print(Panel(summary, title="Download Summary", border_style="blue"))

    console.print()
    if not args.yes and not Confirm.ask("Proceed with download?"):
        console.print("[yellow]Download cancelled.[/yellow]")
        return

    os.makedirs(args.out, exist_ok=True)

    downloaded_files = []
    failed_downloads = []
    failed_extractions = []

    with Progress(
        TextColumn("[bold blue]{task.fields[filename]}", justify="right"),
        BarColumn(bar_width=40),
        "[progress.percentage]{task.percentage:>3.1f}%",
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=args.quiet,
    ) as progress:
        for f in selected_files:
            file_name, _ = _get_file_info(f, original)
            file_id = f["dataFile"]["id"]
            directory = f.get("directoryLabel", "")

            dl_url = f"{spec.darus_base_url}/api/access/datafile/{file_id}"
            if original:
                dl_url += "?format=original"

            target_dir = os.path.join(args.out, directory)
            os.makedirs(target_dir, exist_ok=True)
            local_path = os.path.join(target_dir, file_name)

            try:
                with requests.get(dl_url, headers=headers, stream=True) as r:
                    r.raise_for_status()
                    total_file_size = int(r.headers.get("content-length", 0))

                    task = progress.add_task(
                        "download",
                        filename=file_name[:30],
                        total=total_file_size,
                    )

                    with open(local_path, "wb") as out_f:
                        for chunk in r.iter_content(chunk_size=8192):
                            written = out_f.write(chunk)
                            progress.update(task, advance=written)

                downloaded_files.append(local_path)
            except Exception as e:
                failed_downloads.append((file_name, str(e)))
                err_console.print(f"[red]Failed to download {file_name}:[/red] {e}")

    if args.extract and downloaded_files:
        console.print()
        zip_files = [p for p in downloaded_files if p.endswith(".zip")]
        if zip_files:
            with Progress(
                TextColumn("[bold blue]{task.description}", justify="right"),
                BarColumn(bar_width=40),
                "[progress.percentage]{task.percentage:>3.1f}%",
                TimeRemainingColumn(),
                TextColumn("{task.fields[current_file]}"),
                console=console,
                disable=args.quiet,
            ) as progress:
                for local_path in zip_files:
                    zip_name = os.path.basename(local_path)
                    try:
                        extract_dir = os.path.dirname(local_path)
                        with zipfile.ZipFile(local_path, "r") as zf:
                            members = zf.namelist()
                            task = progress.add_task(
                                f"Extracting {zip_name[:20]}",
                                total=len(members),
                                current_file="",
                            )
                            for member in members:
                                progress.update(task, current_file=os.path.basename(member)[:30])
                                zf.extract(member, extract_dir)
                                progress.advance(task)
                        console.print(f"[green]Extracted:[/green] {zip_name}")
                        if args.remove_zip:
                            os.remove(local_path)
                            console.print(f"[dim]Removed:[/dim] {zip_name}")
                    except Exception as e:
                        failed_extractions.append((zip_name, str(e)))
                        err_console.print(f"[red]Failed to extract {zip_name}:[/red] {e}")

    console.print()
    success_count = len(downloaded_files)
    total_count = len(selected_files)

    if failed_downloads or failed_extractions:
        summary_lines = [f"[green]Downloaded {success_count}/{total_count} file(s)[/green]"]
        if failed_downloads:
            summary_lines.append(f"[red]Failed downloads: {len(failed_downloads)}[/red]")
        if failed_extractions:
            summary_lines.append(f"[red]Failed extractions: {len(failed_extractions)}[/red]")
        console.print(
            Panel("\n".join(summary_lines), title="Complete with errors", border_style="yellow")
        )
    else:
        message = f"[green]Successfully downloaded {success_count} file(s)[/green]"
        if skipped:
            message += f"\nSkipped {len(skipped)} file(s) that were already downloaded"
        console.print(Panel(message, title="Complete", border_style="green"))


def add_info_arguments(parser: argparse.ArgumentParser, spec: DatasetSpec = DDACS_SPEC) -> None:
    """
    Add the options of ``info`` to ``parser``.

    Sibling command lines (e.g. ``rddac``) call this with their own spec, so an
    option added here is available there as well.
    """
    parser.add_argument(
        "--files",
        nargs="?",
        const=spec.default_version,
        metavar="VERSION",
        help="List the files of a dataset version instead "
        f"(default: {spec.default_version}), by the names 'download --files' accepts. "
        "When the output is piped, only the names are printed, one per line.",
    )


def add_download_arguments(parser: argparse.ArgumentParser, spec: DatasetSpec = DDACS_SPEC) -> None:
    """
    Add the arguments and options of ``download`` to ``parser``.

    Shared with sibling command lines in the same way as :func:`add_info_arguments`.
    """
    parser.add_argument(
        "version",
        nargs="?",
        default=spec.default_version,
        help=f"Dataset version (default: {spec.default_version})",
    )
    parser.add_argument("--files", nargs="+", metavar="FILE", help="Specific filenames to download")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Download small test set for demos/testing",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=spec.default_data_dir,
        help=f"Output directory (default: {spec.default_data_dir})",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files that are already in the output directory with the size and MD5 "
        "checksum DaRUS lists; partial or outdated files are downloaded again. "
        "Skipped zips are not extracted again.",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress all output and progress display; implies --yes (runs unattended). "
        "Errors are still reported on stderr.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract downloaded zip files into the same directory as the zip.",
    )
    parser.add_argument(
        "--remove-zip",
        action="store_true",
        help="Delete the zip file after a successful extraction (only with --extract).",
    )


def build_parser() -> argparse.ArgumentParser:
    """The ``ddacs`` argument parser (also used to render the CLI reference)."""
    parser = argparse.ArgumentParser(
        prog="ddacs",
        description="DDACS Dataset CLI - Download simulation data from DaRUS",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--token", help="DaRUS API token (for draft access)")

    subparsers = parser.add_subparsers(dest="command", help="Command")

    info_parser = subparsers.add_parser(
        "info",
        help="Show dataset info and versions",
        description="Display dataset metadata and the available versions with their notes.",
    )
    add_info_arguments(info_parser)

    dl_parser = subparsers.add_parser(
        "download",
        help="Download dataset files",
        description="Download DDACS dataset files from DaRUS repository.",
    )
    add_download_arguments(dl_parser)
    return parser


def main() -> None:
    """CLI entry point for DDACS dataset commands."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "info":
        cmd_info(args)
    elif args.command == "download":
        cmd_download(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

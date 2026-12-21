# CLI Reference

The `ddacs` command line interface downloads the dataset from DaRUS and prints summary information.

## `ddacs info`

Display dataset information and the list of available versions.

```bash
ddacs info
```

<img src="https://raw.githubusercontent.com/BaumSebastian/DDACS/main/docs/images/cli_info.svg" width="900">

### Options

{{ cli_options("info") }}

### Listing the files

`ddacs info --files` lists every file of a dataset version by the name that `ddacs download --files` accepts, with its size and description.

```bash
# Files of the default version
ddacs info --files

# Files of another version
ddacs info --files 2.0

# Piped or redirected, the output is the names only, one per line
ddacs info --files | grep zip
```

## `ddacs download`

Download dataset files from DaRUS.

```bash
ddacs download [VERSION] [OPTIONS]
```

### Arguments

{{ cli_arguments("download") }}

### Options

{{ cli_options("download") }}

### Default behaviour

Zip files are kept on disk by default and are not extracted. This keeps the dataset readable in place by `mlcroissant`, which references zip members through the Croissant manifest. Pass `--extract` to additionally write the HDF5 files to disk, and `--remove-zip` to delete the zip afterwards.

The `--out` directory defaults to `./data`. The same value is used by `ddacs.load(data_dir=...)` and `DDACSDataset(data_dir=...)`, so files written by `ddacs download` are picked up by the Python API without additional configuration.

### Examples

```bash
# Download the small test set ({{ small_download_size() }})
ddacs download --small -y
```

<img src="https://raw.githubusercontent.com/BaumSebastian/DDACS/main/docs/images/cli_download_small.svg" width="900">

```bash
# Download the full dataset (zips kept as is, no extraction)
ddacs download

# Download to a custom directory
ddacs download --out /path/to/data

# Download specific files only
ddacs download --files {{ small_test_files() }}

# Repeat or resume a download: files that are already complete are skipped
ddacs download --skip-existing

# Extract the zip files in place, keep the zip alongside
ddacs download --extract

# Extract and remove the zip after a successful extraction
ddacs download --extract --remove-zip

# Download unattended with no output or progress (implies -y), e.g. in scripts
ddacs download --small --quiet
```

`--quiet` silences the rich panels, tables and progress bars and skips the confirmation prompt, so it is convenient for scripts and CI. Download or extraction failures are still printed to stderr. It applies to `ddacs download` only; `ddacs info` has no quiet mode.

`--skip-existing` compares every file in the output directory with the size and MD5 checksum that DaRUS lists for it. A file that matches is skipped; a partial, changed or missing file is downloaded again. Computing the checksum reads the whole file, which takes a few minutes for one of the large zips and is still far quicker than downloading it. Skipped zips are not extracted again, and a zip deleted with `--remove-zip` no longer counts as downloaded.

After `--extract --remove-zip`, the HDF5 files are no longer wrapped in zips and `mlcroissant` cannot resolve the FileSet. See the [Loose HDF5 recipe](tutorials/loose-h5.md) for the appropriate iteration pattern in that case.

## Global Options

{{ cli_options() }}

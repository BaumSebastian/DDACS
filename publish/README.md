# Publishing the DDACS teaser

Publishes the 22 MB sample (manifest + CSV + one simulation + docs) to **Kaggle**,
**Hugging Face** and **Zenodo**, plus the tutorial notebooks as **Kaggle notebooks**. The full
~640 GB dataset stays on DaRUS; this is the discovery teaser.

The scripts here are committed and run in CI (`.github/workflows/publish.yml`);
only `.staging/` is git-ignored. Releases keep the public surfaces fresh
automatically (secrets live in the repo's `kaggle` / `huggingface` environments):

| Release tag | PyPI | Kaggle kernels | Kaggle dataset | Hugging Face |
|---|---|---|---|---|
| patch/minor (e.g. `3.2.2`) | ✓ | ✓ (regenerated) | — | — |
| major (e.g. `4.0.0`) | ✓ | ✓ | ✓ (one DaRUS fetch, shared) | ✓ |

A minor or major release (tag `X.Y.0`) also gets a release page on GitHub with the
changelog section of that version, written by `release_notes.py`. Patch releases do not.

Zenodo is not part of CI: on a major release, upload the files manually on
zenodo.org (step 4 below prepares a new-version draft via the API if preferred).

Order on a major: publish the new version on **DaRUS first**, then push the tag —
the CI fetch reads DaRUS anonymously at tag time.

## Releasing a dataset version (DaRUS and Zenodo)

```bash
# 1. DaRUS: upload the data files to the draft
python .helper/v3/upload.py push
# 2. DaRUS: build the PDF and put it on the draft, build metadata.json from the draft,
#    upload it last, check the draft (leave out --apply for a preview)
python .helper/v3/upload.py manifest --version 4.0 --apply
# 3. review the draft on DaRUS and click Publish once
# 4. commit docs/metadata.json, then push the release tag
# 5. Zenodo: create the draft of the new version from the same files, then publish it there
ZENODO_API_TOKEN=... python publish/zenodo/upload.py
# 6. check both
python publish/check_manifest.py
```

Nothing is written or copied by hand. The documentation PDF is built in step 2 with the
version of the release in its citation. Step 5 takes `metadata.json` from the repository
and stops if the sample or the PDF is not the file the manifest describes. The Zenodo
version field comes from `docs/metadata.json`.

The Croissant gallery of MLCommons can hold a copy of `docs/metadata.json`, as
`datasets/1.1/ddacs/metadata.json` in `github.com/mlcommons/croissant`. A new dataset version
needs a pull request there with the new file. The check of the last step reports the copy
when it is not the one of the repository.

`metadata.json` links to the files on DaRUS, and a file gets its link when it is
uploaded to the draft. So the data files go first, step 2 builds `metadata.json`
from the draft, uploads it last and checks the draft. All of this is one version.

Never upload `metadata.json` by hand before the data files. If a file is replaced
after step 2, run step 2 again.

## Manual upload commands (ad hoc)

```bash
# from the repo root; SRC points at the data source dir
SRC=<data source dir>

# 1. Kaggle dataset  (first time: use `create` instead of `version`)
DDACS_TEASER_SRC=$SRC ./publish/kaggle/upload.sh version

# 2. Kaggle notebooks -> the dataset's Code tab
./publish/kaggle/kernels/push.sh

# 3. Hugging Face dataset
HF_REPO=BaumSebastian/ddacs-teaser DDACS_TEASER_SRC=$SRC ./publish/huggingface/upload.sh

# 4. Zenodo (creates a new-version DRAFT of the record; review and publish on zenodo.org)
ZENODO_API_TOKEN=... DDACS_TEASER_SRC=$SRC python publish/zenodo/upload.py
```

That's it. Re-run any of them to update that target.

## One-time setup

- **Kaggle CLI**: `.venv/bin/kaggle` (put `.venv/bin` on PATH, or run via `uv`).
  Auth is ambient via `~/.kaggle/access_token`.
- **Hugging Face CLI**: `hf auth login` with a **write** token
  (huggingface.co/settings/tokens).
- **Zenodo**: `ZENODO_API_TOKEN` (scopes `deposit:write` + `deposit:actions`); the record id lives in `zenodo/metadata.json`.
- **Data**: `DDACS_TEASER_SRC=<data source dir>` (the repo's `./data`
  symlink points at a missing mount).

## How each upload works

**`stage_teaser.sh`** builds `publish/.staging/` from `$DDACS_TEASER_SRC`:
`data/{metadata.json, process_parameters.csv, h5/258864.zip}` + `ddacs_documentation.pdf`
+ `README.md`. All uploaders call it first. `metadata.json` is always the repo copy
`docs/metadata.json`, and staging stops if a data file does not have the checksum
stated in it.

| Command | What it uploads | Notes |
|---|---|---|
| `kaggle/upload.sh {create,version}` | staged files + `dataset-metadata.json` | `--dir-mode zip`; Kaggle **auto-extracts** the h5 zip. Page **description + column docs come from `dataset-metadata.json`**, not the README. `version` first pulls current metadata to avoid the "non current" error. |
| `kaggle/kernels/push.sh` | the tutorial notebooks as kernels | `build.py` adapts each (pip install, `ddacs download --small`, ~640 GB CTA) and attaches the dataset. |
| `zenodo/upload.py` | staged files, flat (Zenodo has no folders) | New-version draft of the record in `zenodo/metadata.json`; `publication_date` is set to the upload day. Publish manually on the site. |
| `huggingface/upload.sh` | staged files + `notebooks/` + card | Card = `card-header.md` (YAML) + `teaser/README.md`. HF does **not** extract zips, so `ddacs.load` works off the repo. |

## Editing content (single source)

- **README body** (both cards + the bundled file): `teaser/README.md` — edit once,
  all surfaces update on the next push.
- **HF card YAML** (license, tags): `huggingface/card-header.md`.
- **Kaggle page text** (title, subtitle, description, tags, CSV column docs):
  `kaggle/dataset-metadata.json`.
- **Zenodo record text** (title, description, creators, keywords): `zenodo/metadata.json`.
- **Notebook adaptations**: `kaggle/kernels/build.py` (notebooks themselves stay
  the source of truth in `../notebooks/`).

## Visibility

Kaggle dataset + kernels are made public on the **site** (a public kernel needs a
public dataset first). HF dataset repos are public by default.

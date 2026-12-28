# Gate G4: pre-registration before any R5 training run

`scripts/research/r5_run_matrix.py` refuses to run the 24-run matrix until both lines below are filled in:
- a line `OSF: https://...` giving the OSF registration;
- a line `PREREGISTRATION commit: <hash>` naming a commit that is an ancestor of HEAD.

One-epoch smoke runs (`--smoke`, into `runs/_smoke/`) are allowed before G4. They are not evaluated on test or external sets.

## Status: passed (2026-11-13)

1. ✅ `docs/research/PREREGISTRATION.md` is written and committed. The commit hash is below.
2. ✅ **PI action:** lodge PREREGISTRATION.md on OSF. The step-by-step guide is `docs/research/OSF_REGISTRATION_GUIDE.md`. Short version: (osf.io → Registrations → "OSF Preregistration"). Attach or paste the file, and quote the commit hash. Then replace the placeholder line below with the registration URL.
3. ✅ Commit this file. The matrix then starts (`python scripts/research/r5_run_matrix.py`, about 24–36 GPU-hours).

PREREGISTRATION commit: b81bf61ed3
OSF: https://osf.io/635sf/overview

**Commit history of the registered plan.**
- `91a54aedbc` (R5 part 1) first committed the document.
- `b81bf61ed3` (R5 part 2) is the commit to quote. It adds code for §6 items 3, 7, 8 and 9, which the plan listed but part 1 had not implemented, and it adds clarifications in §8.
- Neither commit trained or evaluated any R5 model beyond 1-epoch smoke runs on validation data.

**Public release (2026-12-29).** The public repository starts with a new history, so the two commits above are not in
it; the authors keep the full history. `PREREGISTRATION.md` has not changed since `b81bf61ed3`: its git blob is
`637a2731f0834d0a007859ac8afc6867438cfa07` in that commit and here
(`git rev-parse HEAD:docs/research/PREREGISTRATION.md`). Other commit hashes in the log, results and
walkthroughs also refer to the full history. The OSF registration is the independent time-stamp.

## Pre-G4 checks done

- Unit tests for the sampler, caliper augmentation, pipeline modes and transform parity, and for the primary-endpoint script on synthetic data: see `R5_WALKTHROUGH.md`.
- Letterbox caches built and keyed: `data/processed/cache/sector_letterbox*/cache_manifest.json`.
- Smoke runs: see `R5_WALKTHROUGH.md`.

## Registration record

- Lodged by the PI on 2026-11-13: https://osf.io/635sf/overview, quoting commit `b81bf61ed3`.
- At the time of this commit OSF showed it as **pending approval**. OSF approves it automatically after 48 h, and the approval date is the submission date.
- The matrix starts after this commit, so the gate time-stamp precedes every full run.

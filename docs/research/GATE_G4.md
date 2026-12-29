# Gate G4: pre-registration before any training run of the main experiment

**Passed on 2026-11-13.** `scripts/research/r5_run_matrix.py` trains the 24 runs only if the two lines below are present and the
commit is part of the history. (Without that history, for example in a source archive, it compares the registered file itself.)

PREREGISTRATION commit: b81bf61ed3
OSF: https://osf.io/635sf/overview

## Record

- `91a54aedbc` first committed [PREREGISTRATION.md](PREREGISTRATION.md).
- `b81bf61ed3` is the registered version. It added code for four analyses that the plan listed but the first version had not
  implemented (section 6, items 3, 7, 8 and 9), and clarifications in section 8.
- Before registration, no model of this experiment was trained or evaluated beyond one- and two-epoch trial runs on validation data.
- The plan was lodged on OSF on 2026-11-13, quoting `b81bf61ed3`. OSF showed it as pending when the gate was committed (`7f61029`);
  OSF approves automatically after 48 hours and uses the submission date.
- Training started after that commit.

## Check it yourself

```bash
git diff b81bf61ed3 HEAD -- docs/research/PREREGISTRATION.md scripts/research/r5_primary_endpoint.py   # prints nothing
git rev-parse HEAD:docs/research/PREREGISTRATION.md    # 637a2731f0834d0a007859ac8afc6867438cfa07
```

The first command shows that the plan and the script for the main result have not changed since registration.

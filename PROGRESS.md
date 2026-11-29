# Progress

The agent updates this file every session. Instructions are in `CLAUDE.md`.

## Open questions for Niccolo

- Where will training run: Kaggle notebooks or HITI lab GPUs?
- Does the RSNA MIRA license allow report text to be sent to a hosted model? Until answered, reports are labelled inside Kaggle with an open-weight model.
- Kaggle API token: needs to be installed on this machine by you (Task 0).
- Do you want to approve each late submission and each long GPU run, or give standing permission within a limit?

## Tasks

- [x] Step 1 — Read competition pages and CSV summaries (28 Nov)
- [x] Step 2 — Data exploration and transfer-syntax scan (28–29 Nov)
- [ ] Task 0 — Setup: Kaggle command-line loop working; answers to the questions above
- [ ] Task 1 — Metadata table (PatientID, laterality, geometry per series and study)
- [ ] Task 2 — Baseline and first late submission
- [ ] Task 3 — Report labeler and soft-label table
- [ ] Task 4 — Left/right classifier
- [ ] Task 5 — Preprocessing module and embedding cache
- [ ] Task 6 — Stage A model (LSTM, six-slot fusion), cross-validated
- [ ] Task 7 — Stage B fine-tuning
- [ ] Task 8 — Full offline inference notebook, scored

## Results

| Date | Model | Gold AUC (pooled out-of-fold) | Leaderboard | Notebook / version | Notes |
|---|---|---|---|---|---|
| | | | | | |

## Log

- **2026-11-28** — Step 1 done. Facts recorded in `docs/pipeline-plan.md` Section 1.
- **2026-11-28** — Step 2 exploration run as `sirkiwi/rsna-knee-step-2-eda` version 1 (CPU, 119 s). Findings in `docs/eda-step2.md`.
- **2026-11-29** — Plan updated to v1.3: six-slot fusion with averaged duplicates, tag-trained left/right classifier, middle 30 slices.
- **2026-11-29** — Transfer-syntax scan run as version 2 of the same notebook (157 s). All 24,371 training series are uncompressed. Plan at v1.4.
- **2026-11-29** — Handoff files written to this folder.

# RSNA Knee Abnormality Detection — agent handoff

You are continuing a project for Niccolo Balestriere (HITI lab, Emory). The goal is a strong late submission to the Kaggle competition **RSNA Knee Abnormality Detection** (`rsna-knee-abnormality-detection`), built from a plan that is already agreed. Steps 1 and 2 of that plan are done. Your job is everything from the first baseline through a full-pipeline inference notebook that scores on the leaderboard.

Read these before doing anything:

1. `docs/pipeline-plan.md` — the agreed pipeline and the reasons behind each decision. This is the source of truth.
2. `docs/eda-step2.md` — what the data actually looks like, with numbers.
3. `PROGRESS.md` — the task checklist and running log. Update it every session.

## Ground rules

These come from Niccolo and are not negotiable without asking him.

- **No winning solutions.** Do not read this competition's Code, Discussion or Leaderboard pages, solution write-ups, solution repos, or papers describing entries to this competition. The point is to build it ourselves. General computer-vision and medical-imaging literature, library documentation, and the competition's Overview, Data and Rules pages are fine. If a search result turns out to describe a solution to this competition, close it and move on.
- **He wants to learn.** This is his first computer-vision and radiology project. Write readable code, put a short comment or markdown cell on every non-obvious choice (why this normalization, why this pooling), and when you report back, explain what you found in plain terms.
- **Python** for all code.
- **The plan changes only on purpose.** If you need to deviate from `docs/pipeline-plan.md`, say why, get his agreement, then update the plan: bump the version, edit the affected section, and add a row to "Decisions and reasons". Keep it to two pages. `docs/pipeline-plan.tex` mirrors the markdown; rebuild the PDF if `pdflatex` is available, otherwise note in `PROGRESS.md` that the PDF is stale.
- **He is short on time.** Batch your questions. When one task is blocked on his answer, move to another task that is not.

## Decisions that need Niccolo

Stop and ask before any of these. They are marked **[ASK]** in the task list.

- Making a competition submission (each one is recorded on his account; the limit is five per day).
- Spending Kaggle GPU quota on a long run (say what it is for and roughly how many hours).
- Where to train: Kaggle notebooks or HITI lab GPUs. Still open; it matters from Task 5 on.
- Which model labels the reports, and where it runs (see the data rule below).
- Anything that makes a notebook, dataset or model public.
- Any change to the plan.

## Data rule

The competition rules forbid passing competition data to anyone who has not accepted the rules, and the data is under RSNA's MIRA license (`http://rsna.org/mira-license`). Niccolo has not yet confirmed what that permits. Until he does:

- Do not send report text to any hosted model or external service. That includes pulling rows of `train.csv` into your own context. Label reports inside Kaggle with an open-weight model and look at aggregate outputs only.
- Do not commit data, reports, or derived label files to a public repository. `.gitignore` already excludes the usual paths.
- Keep every Kaggle notebook and dataset private.

## Where things stand (29 November 2026)

Done:

- **Step 1.** Competition pages and CSV summaries read; facts are in plan Section 1.
- **Step 2.** Exploration and a full transfer-syntax scan, run in the private Kaggle notebook `sirkiwi/rsna-knee-step-2-eda` (two versions). Its cells are compressed one-liners because they were typed through a browser; the readable sources are `eda/knee_eda.py` and `eda/ts_scan.py`. The raw text outputs (`eda_report.txt`, `ts_scan_report.txt`) are in that notebook's output.

The facts you will use most:

- 12 binary labels per study, scored by macro ROC-AUC. 4,407 training studies; only 58 have gold labels; all have a free-text report in one of many languages. The hidden test set is about 1,300 studies with no reports.
- 24,371 series. Every study has sagittal, coronal and axial series. Six series types (plane × fluid-sensitive). 44% of studies repeat a type.
- Median 30 slices per series, 164 per study. About 3% of series have more than 64 slices.
- All training DICOMs are uncompressed. The hidden test set may not be.
- `PatientID` and `Laterality` are in the DICOM headers, not in the CSVs. The laterality tag is usable for about half of studies.
- The competition closed on 22 October 2026. Everything is a late submission: scored, not ranked.

## How work gets run

The data (570 GB) lives only on Kaggle. Nothing is downloaded to this machine. Code is written here and executed in Kaggle notebooks.

- **Kaggle account:** `sirkiwi`. Data mounts at `/kaggle/input/competitions/rsna-knee-abnormality-detection`.
- **Kaggle image (as of 28 Nov):** Python 3.13, pydicom 3.0.2, torch and timm installed. Not installed: pylibjpeg, GDCM, imagecodecs.
- **Recommended loop:** the Kaggle API command-line tool. Each stage is a folder under `kaggle/` holding one script or notebook plus `kernel-metadata.json`. Push it, poll its status, pull its output and log, read them, iterate. The usual commands are `kaggle kernels push -p <folder>`, `kaggle kernels status <owner>/<slug>` and `kaggle kernels output <owner>/<slug> -p <dir>`. Confirm the exact flags and metadata fields with `kaggle kernels --help` and the tool's documentation before relying on them; they were not verified in this project.
- **Setup needs Niccolo [ASK]:** installing the tool and placing his API token. Never print, copy or commit the token.
- **Chaining:** a notebook can take another notebook's output as input, which avoids uploading datasets by hand. Use this to pass metadata tables, label files, embeddings and weights between stages.
- **Limits to respect:** the submission notebook must run with internet off in at most 9 hours. `/kaggle/working` holds roughly 20 GB. Check the current session-length and GPU-quota limits on Kaggle before planning a long run.
- **Smoke-test first.** Every script takes a `--limit N` (or equivalent) so it can run on a few studies in a minute or two before the full run.

Suggested layout (create as needed):

```
kaggle/<stage>/            one runnable stage: script or notebook + kernel-metadata.json
src/kneelib/               shared code (DICOM loading, preprocessing, model), copied or attached to stages
outputs/<stage>/           pulled logs and small result files (gitignored)
docs/                      plan, EDA findings
eda/                       step-2 scripts
```

## Data reference

- `train.csv`: `StudyInstanceUID`, `Report`, then twelve label columns (0/1 for the 58 gold studies, empty otherwise).
- `train_series.csv`, `test_series.csv`: `StudyInstanceUID`, `SeriesInstanceUID`, `Fluid_Sensitive`, `Fat_Suppression`, `Anatomical_Plane` (Sagittal, Coronal, Axial). The two flags are equal in every training row.
- DICOMs: `train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm`, one slice per file. Same layout under `test_series/`.
- `test.csv`: `StudyInstanceUID` only. On Kaggle it lists three example studies; at scoring it is replaced by the full hidden set.
- Submission header, in this exact order (note the apostrophe): `StudyInstanceUID,ACL,MCL,Medial Meniscus,Lateral Meniscus,Medial OA,Lateral OA,PF OA,Effusion,Synovitis,Baker's,Contusion,Fracture`. Read the column order from `sample_submission.csv` instead of typing it.
- Label meanings, from the data page: ACL injury; MCL injury; medial meniscus tear; lateral meniscus tear; osteoarthritis of the medial tibiofemoral compartment; of the lateral tibiofemoral compartment; patellofemoral osteoarthritis; joint effusion; synovitis; Baker's cyst; bone contusion; fracture.

## Remaining work

Do the tasks in order unless one is blocked. Each has a "done when" test; do not tick it in `PROGRESS.md` until that test passes.

### Task 0 — Setup [ASK]

Get the Kaggle command-line loop working with Niccolo, and get his answers on: where to train, the data rule, and standing permission (or not) for submissions and GPU use.

Done when: you can push a trivial private notebook attached to the competition, see it finish, and pull its log.

### Task 1 — Metadata table

One CPU notebook that reads one header per series (use threads; a full pass over first files took 28 seconds) and counts files per series. Write two tables:

- `series_meta`: study and series IDs, plane, fluid flag, slice count, `PatientID`, `Laterality`, rows, columns, pixel spacing, slice thickness, spacing between slices, manufacturer, field strength, acquisition type, series description.
- `study_meta`: `PatientID`; side (L, R or unknown) by agreement across the study's series, with conflicts flagged; which of the six series types are present.

Normalise the laterality tag: `L`, `R` and `RIGHT` occur, as do `B` and empty strings, which count as unknown.

Done when: the tables have 24,371 and 4,407 rows; you have reported the number of distinct patients, studies per patient, laterality coverage (expect about half) and conflicts; and the same code runs on `test_series/`.

### Task 2 — Baseline and first submission (plan step 3)

Purpose: prove the submission plumbing, not score well. Expect an AUC near 0.5.

- Training notebook: the 58 gold studies; one sagittal fluid-sensitive series each (fall back to any sagittal series); middle 30 slices; per-volume normalization; resize; frozen pretrained encoder from `timm`; mean of slice embeddings; a 12-output linear layer. Save the encoder weights and the head to the notebook output.
- Inference notebook: internet off; takes the training notebook's output as input; same loading code; writes `submission.csv`.

The inference notebook must: loop over whatever is in `test.csv`; survive a study with no sagittal fluid-sensitive series; wrap DICOM decoding in a fallback that yields zeros instead of crashing; output finite probabilities for every row and column.

Done when: Niccolo has approved a submission **[ASK]**, a public leaderboard score has come back, and you have measured seconds per study and extrapolated to 1,300 studies.

### Task 3 — Report labeler (plan step 4)

Turn each report into soft labels for the twelve findings. Training-time only.

- **[ASK]** Propose two candidate open-weight multilingual models that can run on a Kaggle GPU, with expected runtime for 4,407 reports. Niccolo picks.
- For each finding output a state (`present`, `absent`, `not_mentioned`) and a confidence in [0, 1]. Also output the side named in the report (L, R, unknown) as a by-product.
- Put a one-line definition of each finding in the prompt. Decide borderline cases (sprain versus tear, chondromalacia versus osteoarthritis, degeneration versus tear) by what agrees with the 58 gold studies, and write the decisions down.
- Some reports are templated ("ACL normal. MCL normal. ..."). Parse those by rule as a cross-check on the model.
- Compare against gold: per-label AUC and agreement on the 58 studies. Because the prompt is tuned on the same 58, treat these numbers as optimistic.
- Calibrate simply. Fifty-eight points cannot support twelve separate calibration curves; use one pooled mapping.
- Soft targets: present → confidence; absent → 1 − confidence; not mentioned → that finding's base rate among report-labelled studies, with a reduced loss weight. Do not take base rates from the gold set: it is enriched for pathology (4.1 findings per study, none normal).

Done when: a label table exists with a target and a weight for every study and finding; gold studies carry their gold labels with a higher weight; and you have reported per-label agreement with gold and the prevalence of each finding.

### Task 4 — Left/right classifier (plan step 5)

A small CNN that says whether a knee is left or right, so every left knee can be mirrored into a right knee.

- Train only on studies whose side is known from the DICOM tag (Task 1). Input: three to five central slices of a coronal series. Split by `PatientID`.
- Do not use flip augmentation here, for the obvious reason.
- Use the tag where present and the classifier elsewhere, in training and at inference.
- Cross-check predictions on untagged studies against the side named in reports (Task 3).

Done when: held-out accuracy on tagged studies is reported. It should be close to perfect, since the fibula sits on the lateral side; anything under about 98% suggests an orientation bug or noisy tags, so investigate before moving on. Every training study then has a side.

### Task 5 — Preprocessing and embedding cache (plan step 5)

Implement plan Section 3 as one shared module used by training and inference.

- Sort slices by position along the slice normal, from `ImagePositionPatient` and `ImageOrientationPatient`.
- Canonical right knee: for left knees, mirror coronal and axial slices across the left-right image axis and reverse the order of sagittal slices. Fix one convention for sagittal order (for example lateral to medial) and make every knee follow it.
- Drop near-empty slices. Choose a threshold, report how many slices it removes.
- Per volume: clip to the 1st–99th percentile, then z-score.
- Crop to the foreground bounding box, pad to square, resize to 384.
- Depth: if a series has more than 60 slices, keep every k-th with k = n // 30. Then take the middle 30; pad shorter series and keep a mask.
- Each slice is fed with its two neighbours as the three input channels.

Cached pixels do not fit: about 820,000 slices at 384×384 is roughly 120 GB. For Stage A, run the frozen encoder inside this stage and cache embeddings (30 per series, 16-bit floats), which is a few GB at most. Shard by study so a run can resume.

**[ASK]** Before the full run, save a montage of a dozen studies after canonicalisation (several left knees included) and show it to Niccolo. Every knee should look like a right knee, with consistent orientation.

Done when: embeddings exist for all 24,371 series with masks, the montage has been reviewed, and the run's time per study is recorded.

### Task 6 — Stage A model (plan Section 5)

Train on cached embeddings, encoder frozen.

- Per series: bidirectional LSTM over the 30 slice embeddings, then masked attention pooling to one vector.
- Fusion: six slots, one per series type. Average the vectors of duplicate series within a type. Use a learned placeholder vector for a missing type. Concatenate the six slots.
- Head: one shared layer to 12 logits. Loss: per-label binary cross-entropy with soft targets and sample weights.
- Validation: 5 folds grouped by `PatientID`, with the gold studies spread evenly across folds. Compute each label's AUC on the pooled out-of-fold predictions for the 58 gold studies, not per fold; a fold holds about 12 gold studies and some labels would have no positives. Report gold AUC (used for model selection) and AUC against report labels (a sanity check only) separately.
- Tune a small grid only: gold weight, not-mentioned weight, hidden size, dropout.
- For Niccolo's learning, run two ablations and report them: one plane versus all six slots, and LSTM versus plain mean pooling.

Done when: there is a results table, the model beats the Task 2 baseline on gold AUC by more than bootstrap noise, and (with approval **[ASK]**) a leaderboard score exists for it.

### Task 7 — Stage B fine-tuning (plan step 6)

Unfreeze the encoder with a learning rate about ten times lower than the head's, with mixed precision and augmentation from plan Section 4 (small rotations, scale, shift, brightness and contrast; the same transform for every slice of a series; no flips; no noise).

This needs pixels, so settle **[ASK]** where it runs first. A study is up to six series of 30 slices; it will not fit in memory naively. Options to weigh and propose: fine-tune the encoder on single series with study labels and then re-extract embeddings; lower the resolution; sample a subset of series or slices per step; gradient checkpointing.

Done when: out-of-fold gold AUC improves on Stage A by more than bootstrap noise, or you and Niccolo agree it is not worth more compute.

### Task 8 — Full inference notebook (plan steps 5–7)

The deliverable. One offline notebook that runs the whole pipeline on the hidden test set: metadata → left/right (tag or classifier) → preprocessing → encoder → per-series model → fusion → head, averaged over folds.

- Bundle JPEG decoders offline as insurance: fetch wheels matching Kaggle's Python version in an internet-on notebook, attach them, install with no index. Test the path on a DICOM you compress yourself.
- A study that fails anywhere gets a fallback prediction (the training base rates), never a crash.
- Measure runtime on a few hundred training studies and extrapolate to 1,300. The ceiling is about 25 seconds per study; aim well under it. Reading alone was about 2 seconds for a median study, single-threaded.

Done when: a full-pipeline late submission has been scored **[ASK]**, the runtime margin is documented, and the plan and `PROGRESS.md` are up to date.

## Pitfalls already known

- Saving a notebook version runs it on the three example test studies; submitting reruns it on the hidden set. Nothing may be hard-coded to the examples.
- `PatientID` and `Laterality` come from DICOM headers. Folds grouped by anything else leak.
- The `Baker's` column name contains an apostrophe.
- The body-part tag is unreliable (some knee series say ANKLE or WRIST). Do not filter on it.
- Macro AUC only cares about ranking. Calibration of the final outputs does not matter; rare labels count as much as common ones.
- With 58 gold studies, a single label's AUC moves a lot by chance (MCL has 9 positives). Judge changes on the mean across labels, with a bootstrap interval.
- Trimming to the middle 30 slices drops edge slices from 31–45-slice series. In sagittal series the collateral ligaments sit near the edges, so watch the MCL score.
- The axial non-fluid slot is empty for 81% of studies.
- Pretrained weights must be saved into a notebook output or dataset while internet is on; the submission notebook cannot download them.

## Working in a loop

Each session:

1. Read `PROGRESS.md`. Pick the first unticked task that is not blocked.
2. Do one coherent piece of it. Smoke-test on a few studies before any full run.
3. Verify against the task's "done when" test. Report numbers exactly as the logs show them, and say when something was sampled or not checked.
4. Update `PROGRESS.md`: tick what is done, add a dated log entry (what ran, the result, the Kaggle notebook and version), and list open questions for Niccolo at the top.
5. If you hit an **[ASK]** item, write the question in `PROGRESS.md`, then continue with any task that does not depend on it. If nothing else can move, stop.

Older copies of two files sit in the folder root (`rsna_knee_pipeline_plan.pdf`, `rsna_knee_step2_eda.ipynb`). The versions under `docs/` and `eda/` are current.

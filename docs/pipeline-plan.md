# RSNA Knee Abnormality Detection: Pipeline Plan

Version 1.4 · 29 November 2026 · Niccolo Balestriere (HITI lab, Emory) with Claude

**Goal.** Build a near-winning model for the RSNA 2026 knee MRI challenge without consulting winning solutions, and learn computer vision and radiology along the way.

**Summary.** Turn radiology reports into soft labels; preprocess every series into a canonical right-knee volume; encode slices with a pretrained 2D CNN, model slice order with an LSTM, fuse the planes, and predict all findings from one shared head.

## 1. Competition and data facts (verified on Kaggle, 28–29 Nov 2026)

Details and sources for the data facts are in `docs/eda-step2.md`.

- **Task:** 12 binary findings per study (ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture), scored by macro ROC-AUC.
- **Labels:** 4,407 training studies. Only 58 have gold labels; every study has a report (4,276 distinct texts, many languages, some templated).
- **Gold positives (of 58):** ACL 24, MCL 9, Medial Meniscus 26, Lateral Meniscus 23, Medial OA 15, Lateral OA 11, PF OA 21, Effusion 35, Synovitis 27, Baker's 12, Contusion 19, Fracture 18. The gold set is enriched for pathology (mean 4.1 findings, no normal study), so it does not estimate prevalence.
- **Series:** 24,371 series, median 5 per study (5th–95th percentile 4–9, maximum 14). Every study has all three planes. The CSV's two sequence flags never differ in training, so there are six series types. Coverage: axial fluid 100%, sagittal non-fluid 97%, coronal fluid 96%, sagittal fluid 94%, coronal non-fluid 77%, axial non-fluid 19%; 44% of studies repeat a type.
- **Geometry (358-study sample):** median 30 slices per series and 164 per study; 3 mm slices at 3.5 mm spacing; in-plane matrix 256–960, pixels 0.2–0.6 mm; 3% of series have over 64 slices. Orientation is consistent and matches the CSV plane.
- **DICOM:** 570 GB. A full scan found all 24,371 training series uncompressed. The data page still lists JPEG Lossless and JPEG 2000, so the hidden test set may differ, and the Kaggle image lacks the usual pydicom decoder plugins (pylibjpeg, GDCM). `PatientID` is kept.
- **Test:** about 1,300 studies, *without reports*. Notebook limit is 9 hours with no internet; public pretrained models and external data are allowed.
- **Status:** the competition closed on 22 October 2026, so this is a late submission.
- **Laterality:** the DICOM tag gives a usable left/right for about half of studies; roughly half of reports name a side.
- **Data rule:** competition data must not be passed to non-participants (RSNA MIRA license). Check before sending reports to an external LLM service; a local open-weight model avoids the question.
- **Still open:** where to train given the dataset size.

## 2. Labels from reports

- Training-time only, since test studies have no reports.
- A pretrained multilingual LLM (frozen) reads each report in its original language. No separate translation step. Templated reports can also be parsed by rules as a cross-check.
- For each finding it outputs one of three states plus a confidence: *present*, *explicitly absent*, *not mentioned*.
- Soft targets: present → confidence; absent → 1 − confidence; not mentioned → a prior near the finding's base rate, with a reduced loss weight.
- Check the confidences against the gold studies and recalibrate before using them as targets.
- Gold labels always override report-derived labels and get a higher sample weight.

## 3. Preprocessing (identical for train and test)

1. **Series:** take plane and sequence flags from the series CSV. Sort slices by `ImagePositionPatient`. Wrap decoding in a fallback and bundle JPEG decoders offline, in case hidden test files are compressed.
2. **Laterality:** convert every left knee to a right knee. Source is the DICOM tag where filled; otherwise a small CNN on central coronal slices, trained only on studies with a filled tag. Coronal and axial: mirror in-plane. Sagittal: reverse the slice order.
3. **Empty slices:** drop slices that are nearly empty.
4. **Intensity:** per volume, clip to the 1st–99th percentile, then z-score.
5. **Crop and resize:** crop in-plane to the foreground bounding box, pad to square, then resize (start at 384, try 512).
6. **Depth:** keep the middle 30 slices of each series; pad shorter series and mask the padding. Series with over 60 slices are first thinned to every k-th slice so the 30 still span the knee.
7. **Cache:** run this once and store compact arrays, so training never touches the raw DICOMs.

## 4. Augmentation (training only, applied on the fly)

- Small affine transforms: rotation of about ±10–15 degrees, scale, shift. Brightness and contrast jitter.
- The same transform is applied to every slice in a series.
- No random flips (they would undo the laterality step) and no added noise.

## 5. Model

- **Slice encoder:** one pretrained 2D CNN shared across planes. Input is a slice with its two neighbours as the three channels.
- **Sequence model:** a bidirectional LSTM over each series' 30 slice embeddings, followed by masked attention pooling to one vector per series.
- **Fusion:** one slot per series type (six). Average the vectors of duplicate series within a type, use a learned placeholder for a missing type, then concatenate the six slots.
- **Head:** one shared layer producing 12 logits. Loss is per-label binary cross-entropy with soft targets and sample weights.
- **Stage A (baseline):** freeze the encoder, cache slice embeddings once, train only the LSTM and head. Experiments take minutes.
- **Stage B:** unfreeze the encoder with a learning rate about 10 times lower than the head's, using mixed precision.

## 6. Validation

- 5-fold split grouped by `PatientID`. Gold studies are spread across folds, so each is validated exactly once and trains (with higher weight) in the other folds.
- Report two numbers separately: AUC on gold studies (used for model selection) and AUC on report-labelled studies (a sanity check only, since it measures agreement with the labeler).
- Judge changes on the mean over labels and folds. With so few gold studies, a single rare finding's AUC is close to noise.

## 7. Inference

- Images only; the text model plays no part. Offline notebook with the same preprocessing code and a fold ensemble.
- Runtime: about 1,300 studies in 9 hours is a ceiling of roughly 25 seconds per study. Reading a median study took roughly 2 seconds single-threaded in one test, so the model has most of the budget.

## 8. Order of work

1. *Done:* read the Kaggle pages and CSV summaries (Section 1).
2. *Done:* exploration notebook and transfer-syntax scan on Kaggle (details in `docs/eda-step2.md`).
3. Submit a crude end-to-end baseline (frozen encoder, sagittal fluid-sensitive series, gold labels only) to prove the inference notebook works.
4. Build the report labeler and calibrate it on gold.
5. Train the left/right classifier, then add the full preprocessing and six-slot fusion.
6. Unfreeze the encoder and tune.
7. Ensemble folds and fit the runtime limit.

## 9. Decisions and reasons

| Dropped or changed | Reason |
|---|---|
| Coordinate model with 9 slices around a center | Medial and lateral compartments are several centimetres apart; a narrow slab cuts out findings. Keep all slices and crop in-plane. |
| 3D CNN encoder | Knee MRI has thick, widely spaced slices; a 2D encoder with an LSTM across slices suits this better and can use pretrained weights. |
| Random flips | Labels are compartment-specific (medial vs. lateral), so a flip changes their meaning. Canonicalise laterality instead. |
| Padding every series to 100 slices | The median series has 30 slices, so most of the input would be zeros. |
| Attention pooling across series | Every study has all three planes and only six series types, so averaging duplicates and concatenating fixed slots is simpler. |
| Twelve separate MLP heads | They overfit with few labels; a shared head lets correlated findings help each other. |
| Translate-then-classify | Translation can lose medical nuance; a multilingual model reads the report directly. |
| All gold studies held out for validation | They are the only trustworthy labels, so they rotate through folds instead. |
| Permanently frozen CNN | ImageNet features transfer only partly to MRI. Frozen is the baseline, fine-tuning is Stage B. |

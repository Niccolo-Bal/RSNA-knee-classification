# Step 2: Data Exploration Findings

28 November 2026 (pipeline implications updated 29 November to match the plan; transfer-syntax scan added 29 November). Source: private Kaggle notebook `sirkiwi/rsna-knee-step-2-eda` (CPU). Version 1 produced the exploration report (`eda_report.txt` in the notebook output); version 2 added the transfer-syntax scan (`ts_scan_report.txt`). CSV statistics cover all 4,407 studies. Unless stated, DICOM statistics come from a sample: the 58 gold studies plus 300 random ones (1,968 series, one header per series).

## Environment

- Data mounts at `/kaggle/input/competitions/rsna-knee-abnormality-detection`.
- pydicom 3.0.2, torch and timm are installed.
- Not installed: pylibjpeg, GDCM, imagecodecs, dicomsdl, DALI. Pillow is present.

## Labels and reports

- 58 gold studies, none with a missing label.
- Gold positives: ACL 24, MCL 9, Medial Meniscus 26, Lateral Meniscus 23, Medial OA 15, Lateral OA 11, PF OA 21, Effusion 35, Synovitis 27, Baker's 12, Contusion 19, Fracture 18.
- Gold studies average 4.1 findings each (max 9) and none is fully normal. The gold set is enriched for pathology and does not estimate real prevalence.
- Report length: median 977 characters (5th–95th percentile 205–2,453, max 4,743). No empty reports; 131 are duplicates of another report.
- Script: 3,866 Latin, 321 Greek, 220 Cyrillic.
- About half of reports name a side by a crude keyword match (L 1,148, R 922, both 94, none 2,243). The match had a known flaw (Spanish "leve" counted as left), so treat these as rough.

## Series

- 24,371 series. Per study: median 5, 5th–95th percentile 4–9, max 14.
- Every study has sagittal, coronal and axial series.
- `Fluid_Sensitive` and `Fat_Suppression` are equal in every training row, giving six series types.

| Type | Series | Studies with at least one |
|---|---|---|
| Axial, fluid-sensitive | 4,719 | 100% |
| Sagittal, not fluid-sensitive | 5,197 | 96.8% |
| Coronal, fluid-sensitive | 4,624 | 96.4% |
| Sagittal, fluid-sensitive | 4,667 | 94.2% |
| Coronal, not fluid-sensitive | 3,985 | 77.3% |
| Axial, not fluid-sensitive | 1,179 | 19.4% |

- 43.9% of studies have more than one series of the same type.

## DICOM headers (sample)

- 83 distinct tags seen. Useful ones present on all sampled series: `ImageOrientationPatient`, `ImagePositionPatient`, `PixelSpacing`, `SliceThickness`, `InstanceNumber`, `PatientID`, `Manufacturer`. `SeriesDescription` is on 94%, `SpacingBetweenSlices` on 93%.
- **Laterality:** `Laterality` is present on 81% of series but often empty. A usable L or R exists for 175 of 353 sampled studies. `ImageLaterality` is never present. Where both tag and report side were available (94 studies), they agreed in 88.3%; the report-side matcher's flaw accounts for some of the disagreement.
- **Orientation:** the plane computed from `ImageOrientationPatient` matched the CSV plane in 100% of series. Image rows run toward patient-left in every axial and coronal series and toward patient-posterior in every sagittal series.
- **Slices:** per series 5th/50th/95th percentile 18/30/45, max 320. 3.3% of series have more than 64 slices. Per study: median 164, 95th percentile 378, max 616. No multi-frame files.
- **Geometry:** slice thickness median 3 mm (2–4), spacing median 3.5 mm (2.9–5.2). In-plane matrix median 512 (256 to about 900–960). Pixel size median 0.31 mm (0.18–0.62).
- **Acquisition:** 2D for 1,814 series, 3D for 67. Field strength 1.5 T for about 1,120 series and 3 T for 757. Vendors: Siemens, Philips, GE, some Toshiba. Bits stored: 12 (1,495) or 16 (473). All MONOCHROME2.
- **Body part tag** is noisy (some series say ANKLE or WRIST), so do not filter on it.
- **Decode speed:** 0.013 s per slice for one 30-slice 384×384 series, read with pydicom from the mounted input.

## Transfer syntax (full scan)

- Scanned the first file of every series: all 24,371 training series and the 15 example test series are Explicit VR Little Endian (uncompressed). No study has a compressed or unreadable series.
- 300 random series were read file by file; none mixes syntaxes.
- The scan listed 819,635 DICOM files and took 28 s with 32 threads.
- The data page still says JPEG Lossless, JPEG 2000 and Implicit VR also occur. None is in the data we can see, so if they exist they are in the hidden test set (about 1,300 studies), which cannot be scanned.

## Test files

- `test.csv` has only `StudyInstanceUID`. `test_series.csv` has the same five columns as training.

## What this means for the pipeline

These follow the decisions in `docs/pipeline-plan.md`.

1. **Series fusion.** One slot per series type (six). Duplicate series within a type are averaged, a missing type gets a learned placeholder, and the six slots are concatenated. Axial non-fluid is missing in 81% of studies, so that slot is mostly the placeholder.
2. **Laterality.** The tag covers about half of studies. The rest get a small left/right CNN on central coronal slices, trained only on studies with a filled tag. Tag values need normalising (L, R, RIGHT, B and empty all occur). Orientation is consistent, so mirroring rules are simple.
3. **Depth.** Keep the middle 30 slices per series, padding and masking shorter ones. The median series has 30 slices, so most are untouched. Series with over 60 slices (about 3%) are thinned to every k-th slice first, or the middle 30 would cover only a thin slab.
4. **Folds.** `PatientID` is available, so group folds by it.
5. **Priors.** Base rates for "not mentioned" findings must come from report-derived labels, not the gold set.
6. **Decoders.** Training needs no extra decoder. For inference, wrap decoding in a fallback so one unreadable file cannot fail the run, and bundle pylibjpeg (with its libjpeg and openjpeg plugins) offline as insurance against compressed files in the hidden test set.
7. **Runtime.** Reading a median study takes roughly 2 s single-threaded, against a ceiling of about 25 s per study.
8. **Storage.** 819,635 slices. Cached at 384×384 8-bit that is about 120 GB, more than Kaggle's working directory holds. Stage A can cache embeddings instead (a few GB at most). Stage B needs pixels, so either read DICOMs on the fly or train on lab storage.

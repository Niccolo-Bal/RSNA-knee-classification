# RSNA Knee Abnormality Detection: step-2 exploration.
# Prints a compact text report: labels, reports, series types, DICOM tags,
# laterality, geometry, decode speed. Reads headers for a sample of studies only.
import os, re, glob, time, random, collections, warnings
import numpy as np, pandas as pd
import pydicom
warnings.filterwarnings('ignore')
_buf = []


def P(*a):
    print(*a, flush=True); _buf.append(' '.join(str(x) for x in a))


q = lambda s: [round(float(x), 2) for x in pd.Series(s).astype(float).quantile([.05, .5, .95, 1])]

cands = ['/kaggle/input/rsna-knee-abnormality-detection',
         '/kaggle/input/competitions/rsna-knee-abnormality-detection']
cands += [os.path.dirname(p) for p in glob.glob('/kaggle/input/*/train.csv') + glob.glob('/kaggle/input/*/*/train.csv')]
cands += [os.environ.get('KNEE_ROOT', '')]
R = [c for c in cands if c and os.path.exists(c + '/train.csv')][0]
P('ROOT', R, '| pydicom', pydicom.__version__)
mods = []
for m in ['pylibjpeg', 'openjpeg', 'libjpeg', 'gdcm', 'PIL', 'imagecodecs', 'dicomsdl', 'nvidia.dali', 'timm', 'torch']:
    try:
        __import__(m); mods.append(m)
    except Exception:
        mods.append('NO-' + m)
P('modules:', ' '.join(mods))

tr = pd.read_csv(R + '/train.csv'); ts = pd.read_csv(R + '/train_series.csv')
L = [c for c in tr.columns if c not in ('StudyInstanceUID', 'Report')]
g = tr[tr[L[0]].notna()]


def sec_a():
    P('\n[A] studies', len(tr), '| gold', len(g), '| gold rows with a missing label', int(g[L].isna().any(axis=1).sum()))
    P('gold positives:', {c: int(g[c].sum()) for c in L})
    k = g[L].sum(1)
    P('findings per gold study: mean %.1f | all-negative %d | max %d' % (k.mean(), int((k == 0).sum()), int(k.max())))
    rl = tr.Report.fillna('').str.len()
    P('report chars q05/50/95/max', q(rl), '| empty', int((rl < 20).sum()), '| duplicated', int(tr.Report.duplicated().sum()))
    rng = {'Cyrillic': (0x400, 0x4ff), 'Greek': (0x370, 0x3ff), 'Thai': (0xe00, 0xe7f), 'CJK': (0x4e00, 0x9fff), 'Arabic': (0x600, 0x6ff)}

    def script(t):
        for n, (a, b) in rng.items():
            if sum(a <= ord(ch) <= b for ch in t) > 20:
                return n
        return 'Latin'
    P('report script:', tr.Report.fillna('').map(script).value_counts().to_dict())
    rt = r'\bright\b|derech|droit|rechts|\bsağ\b|\bdesn|δεξι|дясн|\bdestr|ขวา|右'
    lf = r'\bleft\b|izquierd|gauche|links|\bsol\b|lijev|\blevo|αριστερ|ляв|sinistr|ซ้าย|左'
    a = tr.Report.fillna('').str.contains(rt, flags=re.I); b = tr.Report.fillna('').str.contains(lf, flags=re.I)
    tr['side_txt'] = np.where(a & ~b, 'R', np.where(b & ~a, 'L', np.where(a & b, 'both', 'none')))
    P('side named in report (crude keywords):', tr.side_txt.value_counts().to_dict())


def sec_b():
    n = ts.groupby('StudyInstanceUID').size()
    P('\n[B] series', len(ts), '| per study q05/50/95/max', q(n))
    ts['type'] = ts.Anatomical_Plane.str[:3] + '_fl' + ts.Fluid_Sensitive.astype(str) + '_fs' + ts.Fat_Suppression.astype(str)
    P('type counts:', ts.type.value_counts().to_dict())
    pv = pd.crosstab(ts.StudyInstanceUID, ts.type)
    P('% studies with >=1 of type:', (pv > 0).mean().mul(100).round(1).to_dict())
    pl = pd.crosstab(ts.StudyInstanceUID, ts.Anatomical_Plane)
    P('% studies with plane:', (pl > 0).mean().mul(100).round(1).to_dict(), '| all three %.1f' % ((pl > 0).all(axis=1).mean() * 100))
    P('pct studies with >1 series of one type: %.1f' % ((pv > 1).any(axis=1).mean() * 100),
      '| Fluid != FatSup rows:', int((ts.Fluid_Sensitive != ts.Fat_Suppression).sum()))
    P('pct studies with a sagittal fluid-sensitive series: %.1f' % ((pv.filter(like='Sag_fl1').sum(axis=1) > 0).mean() * 100))


random.seed(0)
ids = list(g.StudyInstanceUID) + random.sample(list(tr.StudyInstanceUID), min(300, len(tr)))
sub = ts[ts.StudyInstanceUID.isin(ids)]
KEYS = ['Laterality', 'ImageLaterality', 'BodyPartExamined', 'PatientPosition', 'Manufacturer', 'MagneticFieldStrength',
        'PhotometricInterpretation', 'BitsStored', 'MRAcquisitionType', 'PatientSex', 'Modality']
PL = ['Sagittal', 'Coronal', 'Axial']


def fnum(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def sec_c():
    tags = collections.Counter(); vals = collections.defaultdict(collections.Counter); rows = []
    t0 = time.time()
    for r in sub.itertuples():
        d = f'{R}/train_series/{r.StudyInstanceUID}/{r.SeriesInstanceUID}'
        try:
            fs = sorted(os.listdir(d)); ds = pydicom.dcmread(d + '/' + fs[len(fs) // 2], stop_before_pixels=True)
        except Exception as e:
            vals['READ_ERR'][type(e).__name__] += 1; continue
        for e in ds:
            tags[e.keyword or str(e.tag)] += 1
        for k in KEYS:
            vals[k][str(ds.get(k, '<absent>'))] += 1
        vals['TransferSyntax'][ds.file_meta.TransferSyntaxUID.name] += 1
        iop = ds.get('ImageOrientationPatient'); pl = '?'; rowdir = '?'
        if iop is not None and len(iop) == 6:
            v = [float(x) for x in iop]
            pl = PL[int(np.argmax(np.abs(np.cross(v[:3], v[3:]))))]
            rowdir = 'LPS'[int(np.argmax(np.abs(v[:3])))] + ('+' if v[:3][int(np.argmax(np.abs(v[:3])))] > 0 else '-')
        ps = ds.get('PixelSpacing') or [np.nan]
        rows.append(dict(sid=r.StudyInstanceUID, n=len(fs), rows=fnum(ds.get('Rows')), cols=fnum(ds.get('Columns')),
                         ps=fnum(ps[0]), th=fnum(ds.get('SliceThickness')), sp=fnum(ds.get('SpacingBetweenSlices')),
                         pl=pl, csv=r.Anatomical_Plane, rowdir=rowdir, frames=fnum(ds.get('NumberOfFrames', 1)),
                         lat=str(ds.get('Laterality', '') or ds.get('ImageLaterality', '') or ''),
                         ipp=ds.get('ImagePositionPatient') is not None))
    D = pd.DataFrame(rows)
    P('\n[C] sampled', len(D), 'series from', len(ids), 'studies in %.0fs' % (time.time() - t0))
    P('tags present (%d), with %% of series:' % len(tags))
    P(', '.join(f'{k}:{v * 100 // len(D)}' for k, v in sorted(tags.items())))
    for k, v in vals.items():
        P(' ', k, dict(v.most_common(6)))
    P('slices/series', q(D.n), '| rows', q(D.rows), '| cols', q(D.cols))
    P('pixel mm', q(D.ps.dropna()), '| thickness mm', q(D.th.dropna()), '| spacing mm', q(D.sp.dropna()))
    P('series >64 slices: %.1f%% | multiframe: %d | has ImagePositionPatient: %.1f%%' % ((D.n > 64).mean() * 100, int((D.frames > 1).sum()), D.ipp.mean() * 100))
    P('plane from orientation == CSV plane: %.1f%% | row direction by plane:' % ((D.pl == D.csv).mean() * 100),
      D.groupby('csv').rowdir.agg(lambda s: {k: int(v) for k, v in s.value_counts().head(3).items()}).to_dict())
    P('median thickness by plane:', D.groupby('csv').th.median().round(1).to_dict(), '| median slices by plane:', D.groupby('csv').n.median().to_dict())
    P('slices per study q05/50/95/max', q(D.groupby('sid').n.sum()))
    s = D[D.lat.isin(['L', 'R'])].groupby('sid').lat.first()
    if len(s) and 'side_txt' in tr:
        m = tr.set_index('StudyInstanceUID').side_txt.reindex(s.index)
        ok = m.isin(['L', 'R'])
        P('laterality tag: %d of %d sampled studies | agrees with report side: %.1f%% of %d comparable'
          % (len(s), D.sid.nunique(), (s[ok] == m[ok]).mean() * 100, int(ok.sum())))
    else:
        P('laterality tag: none usable in sample')


def sec_d():
    P('\n[D] full-series decode timing, one series per transfer syntax')
    seen = set()
    for r in sub.sample(frac=1, random_state=0).itertuples():
        d = f'{R}/train_series/{r.StudyInstanceUID}/{r.SeriesInstanceUID}'; x = '?'
        try:
            fs = os.listdir(d)
            x = pydicom.dcmread(d + '/' + fs[0], stop_before_pixels=True).file_meta.TransferSyntaxUID.name
            if x in seen:
                continue
            seen.add(x); t = time.time(); a = [pydicom.dcmread(d + '/' + f).pixel_array for f in fs]
            P('  %s | %d slices %s %s | %.3f s/slice' % (x, len(fs), a[0].shape, a[0].dtype, (time.time() - t) / len(fs)))
        except Exception as e:
            P('  FAIL', x, type(e).__name__, str(e)[:90])
        if len(seen) >= 4:
            break


def sec_e():
    te = pd.read_csv(R + '/test_series.csv')
    P('\n[E] test.csv cols', list(pd.read_csv(R + '/test.csv').columns), '| test_series', te.shape, list(te.columns))
    P('top-level:', sorted(os.listdir(R)))


for f in (sec_a, sec_b, sec_c, sec_d, sec_e):
    try:
        f()
    except Exception as e:
        P('SECTION', f.__name__, 'FAILED:', type(e).__name__, str(e)[:200])
P('\nDONE')
if os.path.isdir('/kaggle/working'):
    open('/kaggle/working/eda_report.txt', 'w').write('\n'.join(_buf))

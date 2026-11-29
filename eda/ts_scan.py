# Transfer-syntax scan: one file per series for every train and test series,
# plus a within-series check and a decode test with the stock Kaggle image.
import os, time, random
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, pydicom
from pydicom.filereader import read_file_meta_info
R = os.environ.get('KNEE_ROOT', '/kaggle/input/competitions/rsna-knee-abnormality-detection')
out = []


def P(*a):
    print(*a, flush=True); out.append(' '.join(str(x) for x in a))


def first(j):
    split, sid, ser = j
    d = f'{R}/{split}_series/{sid}/{ser}'
    try:
        fs = sorted(os.listdir(d))
        return (split, sid, ser, len(fs), read_file_meta_info(d + '/' + fs[0]).TransferSyntaxUID.name)
    except Exception as e:
        return (split, sid, ser, 0, 'ERR ' + type(e).__name__)


def n_syntaxes(r):
    d = f'{R}/{r[0]}_series/{r[1]}/{r[2]}'
    return len({read_file_meta_info(d + '/' + f).TransferSyntaxUID.name for f in os.listdir(d)})


jobs = []
for split in ('train', 'test'):
    df = pd.read_csv(f'{R}/{split}_series.csv')
    jobs += [(split, a, b) for a, b in zip(df.StudyInstanceUID, df.SeriesInstanceUID)]
t0 = time.time()
with ThreadPoolExecutor(32) as ex:
    res = list(ex.map(first, jobs))
D = pd.DataFrame(res, columns=['split', 'sid', 'ser', 'n', 'ts'])
P('[TS] scanned', len(D), 'series in %.0fs' % (time.time() - t0), '| files', int(D.n.sum()))
plain = D.ts.str.contains('Little Endian') & ~D.ts.str.contains('Deflated')
for s, g in D.groupby('split'):
    P(s, 'series by syntax:', g.ts.value_counts().to_dict())
    P(s, 'studies with a compressed or unreadable series:', g[~plain.loc[g.index]].sid.nunique(), 'of', g.sid.nunique())
random.seed(1)
good = [r for r in res if r[3] > 0]
with ThreadPoolExecutor(32) as ex:
    k = list(ex.map(n_syntaxes, random.sample(good, min(300, len(good)))))
P('series with more than one syntax, among', len(k), 'read in full:', sum(x > 1 for x in k))
comp = D[~plain & ~D.ts.str.startswith('ERR')]
for ts, g in comp.groupby('ts'):
    ok = 0; err = ''; sec = 0.0
    for r in g.head(5).itertuples():
        d = f'{R}/{r.split}_series/{r.sid}/{r.ser}'
        try:
            t = time.time(); pydicom.dcmread(d + '/' + sorted(os.listdir(d))[0]).pixel_array; sec = time.time() - t; ok += 1
        except Exception as e:
            err = type(e).__name__ + ': ' + str(e)[:160]
    P('decode test |', ts, '|', len(g), 'series |', ok, 'of', min(5, len(g)), 'decoded with the stock image | last %.3fs |' % sec, err)
P('[TS] DONE')
if os.path.isdir('/kaggle/working'):
    open('/kaggle/working/ts_scan_report.txt', 'w').write('\n'.join(out))

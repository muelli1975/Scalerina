"""One-off verification of the known slow 1.2 against 1.1 and this run's regular ZIP."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from ui_evidence import digest

baseline = {
    'release': ('1.1', 'c87b8c4097cfcce3c35b23be69af296f765e9dd8cbd1c7458072513f01360a87'),
    'previous': ('1.2', '0399b3088bd6a6f4286802d1a5548d7df986d44889c00b4a04ea9afde13d6ffb')
}


def historical(key):
    # Runs in its own directory, never loading a current build manifest.
    from ui_launch import observe, settings, scale, sha, build
    assert build is None and os.environ['REVIEW_SHA']==sha
    rows=[]
    try:
        for dpi in (144,120,96):
            scale(dpi)
            settings.unlink(missing_ok=True)
            for i in (0,1):
                row=observe(dpi,i)
                assert row['exit']==0 and row['exe_sha256']==sha
                rows.append(row)
                Path('observations.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    finally:
        scale(96)


def compare():
    folder=Path('ui-results')
    manifest=json.loads((folder/'launch-build.json').read_text())
    assert manifest['mode']=='regular' and manifest['launch_status']=='passed'
    current=json.loads((folder/'normal.json').read_text())
    records={'current':dict(archive=manifest['archive_sha256'],rows=current)}
    for key,(version,expected) in baseline.items():
        cwd=Path('comparison')/key
        archive,=(cwd/'ui-package').glob('*.zip')
        assert digest(archive)==expected
        with zipfile.ZipFile(archive) as z, z.open('Scalerina/Scalerina.exe') as exe:
            import hashlib
            binary=hashlib.file_digest(exe,'sha256').hexdigest()
        if key=='previous':
            assert binary=='b2d5570d7297ef9c82b83ce5bc48f12533dbc8bef5c2a0513cabc514831e8335'
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'Scalerina',version,key],
                       cwd=cwd,check=True,env={**os.environ,'REVIEW_SHA':binary},timeout=420)
        records[key]=dict(archive=expected,rows=json.loads((cwd/'observations.json').read_text()))
    (folder/'comparison.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    for key,item in records.items():
        r=item['rows']
        assert len(r)==6 and {(t['target'],t['iteration']) for t in r}=={
            (d,i) for d in (96,120,144) for i in (0,1)}
        for t in r:
            print('START',key,t['target'],t['iteration'],t['visible'][0][0],
                  t['first'],t['settled'],t['tab_seconds'],t['exe_sha256'],flush=True)
            assert t['responsive'] and t['tab_seconds'] and t['exit']==0
            assert t['monitor']==t['target']
    print('Historical comparison only. The current build keeps its independent launch limits.')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[3] in baseline:
        historical(sys.argv[3])
    else:
        compare()

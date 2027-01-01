"""Install only the verified Pico Pro reports, preserving any outside edits."""
import json,sys,os
from pathlib import Path
from check_package import ROOT,CACHE,RELEASE,check_list,sha

def install():
    assert __debug__ and sys.argv[1:] in ([],['--verify-models'])
    dest=Path.home()/'Downloads'/'Pico-pro'
    assert dest.is_dir() and not dest.is_symlink()
    existing=('Open Pico Pro.md','SHA256SUMS.txt')
    names=('Results.json','Evidence.zip','Scores and sources.md','REPORT-SHA256.txt')
    assert check_list(RELEASE,RELEASE/'REPORT-SHA256.txt')==set(existing+names[:-1])
    for name in existing:assert sha(dest/name)==sha(RELEASE/name) and not (dest/name).is_symlink()
    report=json.loads((RELEASE/'Results.json').read_bytes())
    assert set(report['editions'])=={'4B','9B'}
    for size,record in report['editions'].items():
        file=dest/f'Pico-Pro-{size}.html'
        assert not file.is_symlink() and file.stat().st_size==record['artifact']['fileBytes']
        assert record['completed']==7 and record['protocolSHA']==sha(ROOT/'results'/size/'protocol-lock.json')
        if '--verify-models' in sys.argv:assert sha(file)==record['artifact']['fileSHA256']
    receipt=CACHE/'installed-reports.json'
    old=json.loads(receipt.read_bytes()) if receipt.exists() else {}
    hashes={name:sha(RELEASE/name) for name in names}
    for name in names:
        target=dest/name
        assert not target.is_symlink()
        if target.exists() and sha(target) not in (hashes[name],old.get(name)):
            raise RuntimeError(f'Preserving an externally changed file: {target}')
    for name in names:
        target=dest/name
        if target.exists() and sha(target)==hashes[name]:continue
        tmp=dest/('.pico-report-'+str(os.getpid())+'-'+name)
        with tmp.open('xb') as f:f.write((RELEASE/name).read_bytes())
        assert sha(tmp)==hashes[name]
        tmp.replace(target)
    assert check_list(dest,dest/'REPORT-SHA256.txt')==set(existing+names[:-1])
    receipt.write_text(json.dumps(hashes,indent=2)+'\n')
    for name in names:print(name,(dest/name).stat().st_size,hashes[name])
    print('Verified report installation',report['asOfUTC'],dest)

if __name__=='__main__':install()

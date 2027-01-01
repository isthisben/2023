"""Verify our own export in a clean directory, with optional end-to-end regrading.

This is the maintainer's check run against the local, trusted source tree.
For the standalone read-only check, use verify_release.py in an extracted ZIP.
"""
import hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.cache'
RELEASE=ROOT/'release'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def check_list(root,path):
    result=set()
    for row in path.read_text().splitlines():
        expected,name=row.split('  ',1)
        p=root/name
        assert p.resolve().is_relative_to(root.resolve()) and name not in result
        assert sha(p)==expected,name
        result.add(name)
    return result
def verify(root,regrade=False):
    assert check_list(RELEASE,RELEASE/'REPORT-SHA256.txt')=={
        'Open Pico Pro.md','SHA256SUMS.txt','Scores and sources.md','Results.json','Evidence.zip'}
    with zipfile.ZipFile(RELEASE/'Evidence.zip') as archive:
        paths=set(archive.namelist())
        assert len(paths)==len(archive.namelist()) and archive.testzip() is None
        assert sum(file.file_size for file in archive.infolist())<160<<20
        for name in paths:
            p=Path(name)
            assert not p.is_absolute() and '..' not in p.parts
            # Only run reviewed project code that is exactly the local version.
            if p.parts[0] in ('scripts','test','src','vendor','docs'):
                assert archive.read(name)==(ROOT/p).read_bytes(),name
        archive.extractall(root)
    assert check_list(root,root/'EVIDENCE-SHA256.txt')==paths-{'EVIDENCE-SHA256.txt'}
    for name in ('Results.json','Scores and sources.md','Open Pico Pro.md','SHA256SUMS.txt'):
        assert (root/name).read_bytes()==(RELEASE/name).read_bytes()
    def run(*cmd,timeout=420):
        result=subprocess.run(cmd,cwd=root,check=False,timeout=timeout,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        if result.returncode:
            print(result.stdout[-2400:].decode(errors='replace'),flush=True)
            raise RuntimeError(f'{cmd[1]} exited {result.returncode}')
        return result.stdout
    result=run(sys.executable,'scripts/verify_release.py')
    print(result.decode().strip(),flush=True)
    info=load(root/'Results.json')
    cache=root/'.cache'
    (cache/'test').mkdir(exist_ok=True,parents=True)
    (cache/'bench').mkdir(exist_ok=True)
    shutil.copyfile(CACHE/'test/rans.wasm',cache/'test/rans.wasm')
    (root/'dist').mkdir()
    if regrade:
        for filename in [*load(root/'test/datasets.lock.json'),'drop_dataset.zip','python-wasi.zip']:
            assert Path(filename).name==filename
            shutil.copyfile(CACHE/filename,cache/filename)
        run(sys.executable,'test/wasi.py')
        assert load(cache/'bench/wasi-check.json')==load(root/'results/wasi-check.json')
    for size,edition in info['editions'].items():
        name=edition['artifact']['file']
        assert name==f'Pico-Pro-{size}.html'
        (root/'dist'/name).symlink_to(ROOT/'dist'/name)
        run('node','test/replay.mjs',size)
        if regrade:
            keys=[task+'-'+d['style'] for task,d in edition['results'].items()]
            run(sys.executable,'test/preflight.py',size,*keys)
            run(sys.executable,'test/freeze.py',size)
        run('node','test/trace.mjs','restore',size)
        print(size,'exact original prediction bytes restored from token IDs',flush=True)
        if not regrade:continue
        base=root/'results'/size
        (base/'scores').rename(base/'archived-scores')
        (base/'summary.json').rename(base/'archived-summary.json')
        run(sys.executable,'test/scoreboard.py',size,'--grade',timeout=1700)
        assert load(base/'summary.json')==edition
        for path in (base/'scores').glob('*.csv'):assert sha(path)==sha(base/'archived-scores'/path.name)
        print(size,'regraded from source labels and reconstructed outputs. Every credit matched.',flush=True)
    if info.get('supplement'):
        size='9B-think'
        if regrade:run(sys.executable,'test/think.py','prepare')
        else:
            (cache/size/'raw').mkdir(parents=True)
            shutil.copyfile(cache/'9B/raw/bpe',cache/size/'raw/bpe')
        run('node','test/trace.mjs','restore',size)
        if regrade:
            base=root/'results'/size
            (base/'scores').rename(base/'archived-scores')
            (base/'summary.json').rename(base/'archived-summary.json')
            run(sys.executable,'test/think.py','grade')
            assert load(base/'summary.json')==info['supplement']
        print('Additional paired Think receipts restored',flush=True)
    print('Evidence archive verified',sha(RELEASE/'Evidence.zip'),flush=True)

if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--regrade'])
    with tempfile.TemporaryDirectory(prefix='package-',dir=CACHE) as tmp:
        verify(Path(tmp),'--regrade' in sys.argv)

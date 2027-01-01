"""Verify that incomplete report evidence and corrupted time medians are rejected."""
from pathlib import Path
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import sys, tempfile, zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import verify_release as audit

def must_fail(check):
    try:check()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Verification accepted a missing receipt or modified measurement')

def controls(root):
    audit.ROOT=root
    report=audit.load(root/'Results.json')
    with redirect_stdout(StringIO()):
        audit.verify(report,require_tokens=True)
        for size in ('9B','4B'):
            sample=deepcopy(report)
            del sample['editions'][size]
            must_fail(lambda:audit.verify(sample,require_tokens=True))
            for name in ('mac','android'):
                sample=deepcopy(report)
                del sample['devices'][size][name]
                must_fail(lambda:audit.verify(sample,require_tokens=True))
                sample['devices'][size][name]=None
                must_fail(lambda:audit.verify(sample,require_tokens=True))
            device=root/'results'/size/'devices'
            raw=[audit.load(device/f'mac-{i}.json') for i in (1,2,3)]
            receipts=[(x['info']['loadMs'],x['runs'][0]['metrics']) for x in raw]
            for metric in ('medianTPS','medianLoadMs','medianFirstMs'):
                stats=deepcopy(report['devices'][size]['mac']['moon'])
                stats[metric]+=1
                must_fail(lambda:audit.check_timings(stats,receipts))
        # This directory is always a private temporary extraction.
        original=root/'tokens'
        other=root/'tokens-offline'
        original.rename(other)
        try:must_fail(lambda:audit.verify(report,require_tokens=True))
        finally:other.rename(original)
    print('Package controls passed for missing editions, device records, output tokens and altered medians.')

if __name__=='__main__':
    assert __debug__
    with tempfile.TemporaryDirectory(prefix='package-test-',dir=ROOT/'.cache') as tmp:
        p=Path(tmp)
        with zipfile.ZipFile(ROOT/'release/Evidence.zip') as archive:
            assert all((p/name).resolve().is_relative_to(p) for name in archive.namelist())
            archive.extractall(p)
        controls(p)

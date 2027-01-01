"""Recompute the reported numbers from the evidence without executing model code.

Run this with Python 3.11+ from an extracted Evidence.zip. Optionally supply
the path to a directory containing the released HTML files. No third-party
modules, network access, model inference, browser or benchmark data required.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]

def load(p):
    return json.loads(p.read_bytes())

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check_tokens(path, score, records):
    payload=load(path)
    assert all(score[k]==v for k,v in payload['stage'].items())
    assert len(payload['rows'])==len(records)
    for r, item in zip(payload['rows'], records, strict=True):
        assert r['id']==item['id'] and r['revision']==score['revision']
        views=r['views']
        assert len(views)==(2 if score['task']=='wino' and score['style'] in ('swap','draft') else 1)
        assert all(v['answer'] is None and v['generated']==len(v['codes']) for v in views)
        assert sum(len(v['codes']) for v in views)==int(item['generated_tokens'])
        if score['thinking']:
            assert all(0<=v['thoughts']<=768 and type(v['fallback']) is bool for v in views)
            assert sum(v['thoughts'] for v in views)==int(item['draft_tokens'])
            assert sum(v['fallback'] for v in views)==int(item['restarts'])
        if score['task'] in ('mmlu','arc','wino','hella'):
            logits=views[0]['logits']
            m=len(logits)
            assert 2<=m<=5 and all(len(v['logits'])==m for v in views)
            assert all(math.isfinite(x) for v in views for x in v['logits'])
            assert 'ABCDE'[max(range(m),key=logits.__getitem__)]==item['first_constrained']
            # Independently map each original option to its position in each view.
            aligned=[sum(v['logits'][(j-k)%m] for k,v in enumerate(views)) for j in range(m)]
            assert 'ABCDE'[max(range(m),key=aligned.__getitem__)]==item['outcome']

def verify_supplement(report):
    info=report['supplement']
    if not info:return
    base=ROOT/'results/9B-think'
    assert info==load(base/'summary.json') and info['exploratory'] and info['completed']==2
    lock=load(base/'protocol-lock.json')
    assert info['protocolSHA']==digest(base/'protocol-lock.json')
    assert info['artifact']==report['editions']['9B']['artifact'] and info['artifact']['fileSHA256']==lock['fileSHA']
    for path,expected in lock['files'].items():
        p=(ROOT/path).resolve()
        assert p.is_relative_to(ROOT) and digest(p)==expected,path
    n=info['count']
    assert n in lock['stages'] and lock['excluded']==200
    for task in ('wino','hella'):
        s=info['results'][task]
        stem=f'{task}-draft.{n}'
        assert s==load(base/'scores'/(stem+'.json'))
        assert s['fileSHA']==lock['fileSHA'] and s['inputSHA']==lock['prompts'][task+'-draft']
        assert s['protocolSHA']==info['protocolSHA'] and s['thinking'] and s['count']==n
        assert s['shots']==report['reference']['tasks'][task]['shots']
        path=base/'scores'/(stem+'.csv')
        assert digest(path)==s['perItemSHA256']
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        primary=report['editions']['9B']['results'][task]
        assert primary['full'] and primary['perItemSHA256']==s['directCSV']
        reference=ROOT/'results/9B/scores'/(task+'-'+primary['style']+'.'+str(primary['count'])+'.csv')
        with reference.open(newline='') as f:direct={r['id']:int(r['credit']) for r in csv.DictReader(f)}
        ordered=sorted(direct,key=lambda uid:hashlib.sha256((lock['seed']+'|'+task+'|'+uid).encode()).hexdigest())
        assert [r['id'] for r in rows]==ordered[200:200+n]
        assert all(int(r['direct_credit'])==direct[r['id']] for r in rows)
        paired=[(int(r['direct_credit']),int(r['credit'])) for r in rows]
        assert all(a in (0,1) and b in (0,1) for a,b in paired)
        assert sum(a for a,b in paired)==s['directCorrect']
        assert sum(b for a,b in paired)==s['sumOfCredits']
        assert sum(b>a for a,b in paired)==s['gained'] and sum(b<a for a,b in paired)==s['lost']
        assert sum(int(r['draft_tokens']) for r in rows)==s['thoughts']
        assert sum(int(r['restarts']) for r in rows)==s['restarts']
        assert round(100*s['sumOfCredits']/n,6)==s['score']
        if (ROOT/'tokens').is_dir():check_tokens(ROOT/'tokens/9B-think'/(stem+'.json'),s,rows)
        print(f"Think paired check {task}, n={n}, {s['directCorrect']} direct and {s['sumOfCredits']} with Think.")

def check_timings(stats, receipts):
    assert len(stats['runs'])==len(receipts)>0
    rates=[]
    for r,(time_ms,m) in zip(stats['runs'],receipts,strict=True):
        assert not m['restarted'] and not m['stopped']
        assert r['tokens']==m['count']==m['finalCount']>1
        assert r['firstMs']==round(m['firstMs'],3)>0 and r['loadMs']==round(time_ms,3)>0
        assert r['decodeMs']==round(m['decodeMs'],3)>0
        rate=1000*(r['tokens']-1)/m['decodeMs']
        assert math.isclose(rate,m['rate'],abs_tol=1e-8) and r['tps']==round(rate,6)
        rates.append(r['tps'])
    assert round(median(rates),3)==stats['medianTPS']
    assert round(min(rates),3)==stats['minTPS'] and round(max(rates),3)==stats['maxTPS']
    assert round(median(r['loadMs'] for r in stats['runs']),2)==stats['medianLoadMs']
    assert round(median(r['firstMs'] for r in stats['runs']),2)==stats['medianFirstMs']

def verify(report, html_dir=None, *, require_tokens=False):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled. Omit the -O flag.')
    source = load(ROOT / 'docs/baselines.json')
    assert report['reference']==source
    baseline = source['tasks']
    assert len(baseline)==7 and set(report['editions'])==set(report['devices'])=={'4B','9B'}
    assert all(set(device)=={'mac','android'} and all(device.values()) for device in report['devices'].values())
    if require_tokens:
        assert (ROOT/'tokens').is_dir(), 'Missing evidence directory with prediction tokens'
        assert bool(report.get('supplement'))==(ROOT/'results/9B-think/summary.json').is_file()
    for size, summary in report['editions'].items():
        base = ROOT / 'results' / size
        lockfile = base / 'protocol-lock.json'
        lock = load(lockfile)
        assert summary == load(base / 'summary.json')
        assert digest(lockfile) == summary['protocolSHA']
        for path, expected in lock['files'].items():
            resolved = (ROOT / path).resolve()
            assert resolved.is_relative_to(ROOT) and digest(resolved) == expected, path
        plan = load(base / 'plan.json')
        artifact = load(base / 'integrity.json')
        assert artifact == summary['artifact'] and artifact['model']==size==summary['model']==lock['model']
        assert plan['fileSHA'] == artifact['fileSHA256'] == lock['fileSHA']
        if html_dir:
            p = html_dir / f'Pico-Pro-{size}.html'
            assert p.name == artifact['file'] and p.stat().st_size == artifact['fileBytes']
            assert digest(p) == lock['fileSHA']
        wins = ties = n_total = full = 0
        assert len(summary['results']) == summary['completed'] == 7
        for task, ref in baseline.items():
            d = summary['results'][task]
            n = d['count']
            key = task + '-' + plan['tasks'][task]['style']
            pre = load(base / 'checks' / (key + '.json'))
            path = base / 'scores' / (key + '.' + str(n) + '.json')
            s = load(path)
            assert all(v == s.get(k) for k, v in d.items())
            assert n in pre['stages'] and n >= plan['tasks'][task]['minimum']
            assert s['fileSHA'] == plan['fileSHA'] and s['inputSHA'] == lock['prompts'][key]
            assert s['phase'] == 'official' and s['protocolSHA'] == digest(lockfile)
            assert s['task'] == task and s['style'] == plan['tasks'][task]['style']
            assert all(s[k] == ref[k] for k in ('shots', 'baseline', 'name', 'metric', 'split'))
            assert s['population'] == ref['count'] and s['full'] == (ref['count'] == n)
            assert s['launches'] and all(launch['fileSHA'] == lock['fileSHA']
                and launch['protocol'] == 'file:' and launch['engine'] == 'webgpu'
                and launch['offline'] and not launch['error'] for launch in s['launches'])
            table = path.with_suffix('.csv')
            assert digest(table) == s['perItemSHA256']
            with table.open('r', newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            if (ROOT / 'tokens').is_dir():
                check_tokens(ROOT / 'tokens' / size / path.name, s, rows)
            ids = [row['id'] for row in rows]
            assert n == len(ids) == len(set(ids))
            assert hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest() == pre['orderedIDHashes'][str(n)]
            credits = [float(row['credit']) for row in rows]
            assert all(0 <= c <= 1 for c in credits)
            assert task == 'drop' or all(c in (0, 1) for c in credits)
            total = math.fsum(credits)
            score = 100 * total / n
            assert abs(total-s['sumOfCredits']) < 1e-6
            assert round(score, 6) == d['score'] and round(score, 1) == d['display']
            gap = round(d['display'] - ref['baseline'], 1)
            assert gap == d['pointGap']
            assert d['outcome'] == ('win' if gap > 0 else 'loss' if gap < 0 else 'tie')
            assert sum(int(row['generated_tokens']) for row in rows) == s['generated']
            if not d['full']:
                v = math.fsum((c - total/n)**2 for c in credits)/(n-1)
                margin = 196 * math.sqrt((1 - n/ref['count'])*v/n)
                assert d['approx95'] == [round(max(0, score-margin), 1), round(min(100, score+margin), 1)]
            wins += gap > 0
            ties += gap == 0
            full += d['full']
            n_total += n
            print(f"{size} {ref['name']:<15} {d['display']:>5.1f}  n={n:>5}  {d['outcome']}")
        assert (wins, ties, 7-wins-ties, full, n_total) == tuple(summary[k] for k in
            ('wins', 'ties', 'losses', 'fullSplits', 'questions'))
        for name, result in report['devices'][size].items():
            assert result == load(base / 'devices' / (name + '.json'))
            assert result['fileSHA'] == lock['fileSHA'] and result['offline']
            if name=='mac':
                raw=[load(base/'devices'/f'mac-{i}.json') for i in (1,2,3)]
                assert all(not x['denied'] and x['info']['offline'] and x['info']['protocol']=='file:'
                    and x['info']['byteLength']==artifact['fileBytes'] and x['info']['backend']=='webgpu' for x in raw)
                for i,prompt in enumerate(('moon','greenhouse')):
                    assert all(x['runs'][i]['text']==result[prompt]['prompt'] for x in raw)
                    check_timings(result[prompt],[(x['info']['loadMs'],x['runs'][i]['metrics']) for x in raw])
            else:
                android=load(base/'devices/android-original.json')
                mobile=android['result']
                assert android['sha256']==lock['fileSHA'] and android['airplaneMode'] and result['emulated']
                assert mobile['offline'] and mobile['protocol']=='content:' and mobile['requestCount']==0
                assert mobile['htmlBytes']==artifact['fileBytes'] and not mobile['hosted']
                check_timings(result['moon'],[(mobile['load'],mobile['metrics'])])
        print(f'{size} verified {n_total:,} item credits and {wins} higher scores.')
    if report.get('supplement'):verify_supplement(report)

if __name__ == '__main__':
    if len(sys.argv) > 2:
        raise SystemExit('Usage: python3 scripts/verify_release.py [directory-with-HTML-files]')
    verify(load(ROOT / 'Results.json'), Path(sys.argv[1]) if len(sys.argv) == 2 else None, require_tokens=True)

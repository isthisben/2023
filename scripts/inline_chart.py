"""Prepare an inline, responsive comparison from the verified release receipts."""
from html import escape
from pathlib import Path
import json
from verify_release import verify

ROOT=Path(__file__).resolve().parents[1]
head='''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scores on seven public benchmark splits</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground);font:13px/1.35 var(--font-sans);font-variant-numeric:tabular-nums}
table{width:100%;border-spacing:0;border-collapse:collapse;table-layout:fixed}
th,td{text-align:right;font-size:13px;padding:10px 0;border-bottom:1px solid var(--border)}
th:first-child{text-align:left;width:132px}
th{font-weight:550}
thead th{font-weight:500;white-space:nowrap;font-size:12px}
tbody td{font-weight:550;font-size:15px}
small{font-size:11px;display:block;font-weight:400;color:var(--muted-foreground)}
th.number{width:88px}th.ref{width:74px}
th.drop{width:auto}td.drop,th.drop{padding:0 12px}
.axis{display:flex;justify-content:space-between;font-size:10px;font-weight:450;color:var(--muted-foreground)}
.plot{position:relative;height:32px;background:linear-gradient(to right,var(--border) 1px,transparent 1px) left center/25% 100%;border-right:1px solid var(--border)}
.plot:before{content:"";position:absolute;top:50%;left:0;right:0;border-top:1px solid var(--border)}
.mark{display:inline-block;width:8px;height:8px;vertical-align:1px;margin-right:5px;border-radius:100%;background:var(--chart-1)}
.s4{background:var(--chart-2);border-radius:1px}
.base{background:var(--muted-foreground);height:12px;width:2px;vertical-align:-1px;border-radius:0}
.plot .mark{position:absolute;transform:translate(-50%,-50%);margin:0;width:10px;height:10px;top:29%}
.plot .s4{top:73%;width:9px;height:9px}
.plot .base{height:30px;width:2px;top:50%}
.gap{position:absolute;display:block;top:29%;height:2px;transform:translateY(-50%);background:var(--chart-1)}
.gap.alt{top:73%;background:var(--chart-2)}
.key{color:var(--muted-foreground);font-size:12px;margin:11px 0 0}
.key b{font-weight:500;color:var(--foreground)}
@media(max-width:570px){th:first-child{width:105px}th.number{width:66px}th.ref{width:60px}.drop{padding:0 6px!important}
thead th{font-size:11px}tbody th{font-size:12px}tbody td{font-size:14px}.mark{margin-right:3px}}
@media(max-width:442px){.drop{display:none}th:first-child{width:32%}th.number{width:23%}th.ref{width:22%}}
</style></head><body>
<table aria-label="Seven public evaluations compared to GPT-3.5 historical reference scores">
<thead><tr><th>Benchmark</th><th class="drop"><div class="axis"><span>0</span><span>25</span><span>50</span><span>75</span><span>100</span></div></th>
<th class="ref"><span class="mark base"></span>GPT-3.5</th>
<th class="number"><span class="mark"></span>Pro 9B</th><th class="number"><span class="mark s4"></span>Pro 4B</th></tr></thead><tbody>'''

def chart(data):
    rows=[head]
    samples=False
    for key,ref in data['reference']['tasks'].items():
        a,b=[data['editions'][size]['results'][key] for size in ('9B','4B')]
        v,u,t=a['display'],b['display'],ref['baseline']
        assert 0<=min(v,u,t) and max(v,u,t)<=100
        samples|=not (a['full'] and b['full'])
        label=escape(ref['name'])
        rows.append(f'<tr><th scope="row">{label}<small>{ref["shots"]}-shot</small></th><td class="drop" aria-hidden="true"><div class="plot">')
        for n,cls in ((v,''),(u,'alt')):
            rows.append(f'<i class="gap {cls}" style="left:{min(n,t)}%;width:{abs(n-t):.1f}%"></i>')
        for n,cls in ((t,'base'),(v,''),(u,'s4')):
            rows.append(f'<span class="mark {cls}" style="left:{n}%"></span>')
        rows.append(f'</div></td><td>{t:.1f}</td>')
        for d in (a,b):
            marker='' if d['full'] else '†'
            rows.append(f'<td>{d["display"]:.1f}<small>n={d["count"]:,}{marker}</small></td>')
        rows.append('</tr>')
    rows.append('</tbody></table><p class="key"><b>Higher is better.</b> Accuracy in percent, pass@1 for HumanEval and F1 × 100 for DROP. ')
    if samples:rows.append('† marks a fixed sample. All other results cover complete public splits. ')
    else:rows.append('Both files completed all seven public splits. ')
    if data['editions']['9B']['results']['wino']['style']=='swap':
        rows.append('WinoGrande used both answer orders. ')
    rows.append('GPT-3.5 scores are from March 2023. HellaSwag used a different, private holdout in that report.</p></body></html>')
    return ''.join(rows)

if __name__=='__main__':
    data=json.loads((ROOT/'release/Results.json').read_bytes())
    verify(data)
    dest=ROOT/'artifacts/score-comparison.html'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(chart(data),encoding='utf-8')
    print(dest)

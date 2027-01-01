"""Audit UI output timings. No benchmarks, warm-up completions or drafts count."""
from pathlib import Path
from statistics import median
import json,math,sys
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def store(p,row):
    p.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(row,indent=2,ensure_ascii=False,sort_keys=True)+"\n"
    if p.exists() and p.read_text()!=text:raise ValueError("Existing evidence differs: "+str(p))
    if not p.exists():p.write_text(text)
def audit(m):
    assert not m["restarted"] and not m["stopped"] and m["count"]==m["finalCount"]>1
    assert 0<m["firstMs"] and 0<m["decodeMs"] and m["firstMs"]+m["decodeMs"]<=m["elapsedMs"]+.01
    rate=(m["finalCount"]-1)*1000/m["decodeMs"]
    assert abs(rate-m["rate"])<1e-8
    return dict(tokens=m["finalCount"],firstMs=round(m["firstMs"],3),decodeMs=round(m["decodeMs"],3),tps=round(rate,6))
def summary(rows):
    return dict(runs=rows,medianTPS=round(median(r["tps"] for r in rows),3),
       medianFirstMs=round(median(r["firstMs"] for r in rows),2),
       medianLoadMs=round(median(r["loadMs"] for r in rows),2),
       minTPS=round(min(r["tps"] for r in rows),3),maxTPS=round(max(r["tps"] for r in rows),3))
def mac(size):
    src=ROOT/'.cache'/size;dest=ROOT/'results'/size/'devices'
    proof=read(src/'integrity.json')
    rows=[read(src/('mac-'+str(i)+'.json')) for i in [1,2,3]]
    data={}
    for i,probe in enumerate(("moon","greenhouse")):
        values=[]
        for j,r in enumerate(rows):
            info=r["info"];entry=r["runs"][i]
            assert info["error"] is None and info["protocol"]=="file:" and info["backend"]=="webgpu" and info["offline"]
            assert info["byteLength"]==proof["fileBytes"] and info["payload"]==proof["decodedBytes"]
            assert r["version"]==rows[0]["version"] and not r["denied"] and not entry["error"] and entry["message"]
            assert entry["text"]==rows[0]["runs"][i]["text"]
            values.append(dict(loadMs=round(info["loadMs"],3),**audit(entry["metrics"])))
            store(dest/f"mac-{j+1}.json",r)
        data[probe]=dict(prompt=rows[0]["runs"][i]["text"],**summary(values))
    data.update(fileSHA=proof["fileSHA256"],host="Apple M5 Pro, 48 GiB",macOS="26.5.2",engine="WebGPU",
        chrome=rows[0]["version"],offline=True,peakTreeBytes=max(r["memory"]["peak"]["total"] for r in rows),
        gpuBufferBytes=rows[0]["info"]["gpuBytes"])
    store(dest/'mac.json',data)
    print(size,'Mac',data['moon']['medianTPS'],data['greenhouse']['medianTPS'],'tok/s',data['moon']['medianLoadMs'],'ms')
def android(size):
    src=ROOT/'artifacts'/size/'android';dest=ROOT/'results'/size/'devices'
    proof=read(ROOT/'.cache'/size/'integrity.json')
    device=read(src/'device.json');report=read(src/f'local-{size}.json');res=report['result']
    assert report['sha256']==proof['fileSHA256'] and report['airplaneMode']
    assert res['ready'] and not res['hosted'] and res['offline'] and not res['error'] and res['requestCount']==0
    assert res['protocol']=='content:' and res['htmlBytes']==proof['fileBytes'] and res['bytes']==proof['decodedBytes']
    assert report['sampleCount']>=10 and report['missedSamples']<report['sampleCount']/4
    result=dict(fileSHA=report['sha256'],device=device,engine=res['backend'],emulated=True,offline=True,
        moon=summary([dict(loadMs=round(res["load"],3),**audit(res["metrics"]))]),
        prompt="Why does the Moon have phases? One short sentence.",peakPSSKiB=report['peakKB']['pss'])
    store(dest/'android.json',result)
    store(dest/'android-original.json',report)
    print(size,'Android emulator',result['moon']['medianTPS'],'tok/s',result['moon']['medianLoadMs'],'ms')
if __name__=="__main__":
    size,*devices=sys.argv[1:]
    assert size in ('4B','9B')
    for dev in devices or ['mac','android']:{'mac':mac,'android':android}[dev](size)

"""Recount all retained numerical coefficients directly from serialized records."""
import hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def inspect(size):
    src=ROOT/'.cache'/size
    data=json.loads((src/'quant.json').read_bytes())
    proof=json.loads((src/'integrity.json').read_bytes())
    with (ROOT/'dist'/proof['file']).open('rb') as f:header=f.read(524288)
    assert b"connect-src 'none'" in header and b'fetch(' not in header and b'XMLHttpRequest' not in header
    assert b'Apache License' in header and b'MIT License' in header and proof['sourceRevision'].encode() in header
    assert re.search(br'\{\{[A-Z_]+\}\}',header) is None
    assert all(t not in header for t in (b'MMLU',b'HumanEval',b'GSM8K',b'WinoGrande',b'HellaSwag'))
    totals=dict(fourBit=0,float32=0,bfloat16=0,tokenizerBytes=0,scaleBytes=0)
    for name,q in data['tensors'].items():
        n=q['bytes']
        assert 0 < n <= 128*2**20
        if name=='bpe':totals['tokenizerBytes']+=n
        elif name=='norm' or name.endswith('.norm'):
            assert n%4==0;totals['float32']+=n//4
        elif name.endswith('.ab'):
            assert n%2==0;totals['bfloat16']+=n//2
        else:
            assert n%34==0;totals['fourBit']+=n//34*64;totals['scaleBytes']+=n//34*2
    params=sum(totals[k] for k in ('fourBit','bfloat16','float32'))
    assert params==proof['parameters']==data['params']
    assert totals['fourBit']//2+totals['scaleBytes']+totals['float32']*4+totals['bfloat16']*2+totals['tokenizerBytes']==proof['decodedBytes']
    assert len({name.split('.')[0] for name in data['tensors'] if name[0].isdigit()})==32
    totals.update(fileSHA=proof['fileSHA256'],parameters=params,fileBytes=proof['fileBytes'],
                  headerSHA=hashlib.sha256(header).hexdigest(),storedBitsPerParameter=8*proof['fileBytes']/params)
    (ROOT/'results'/size/'accounting.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(size,totals['parameters'],'parameters',round(totals['storedBitsPerParameter'],4),'bits per retained parameter including all overhead')
if __name__=='__main__':
    for size in ('4B','9B'):inspect(size)

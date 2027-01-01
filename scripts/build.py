"""Write the reviewed program and notices into the reserved HTML prefix."""
from pathlib import Path
import base64, html, json, os, re, shutil, subprocess, sys, tempfile
from weights import ROOT,CACHE,sha
SRC=ROOT/'src'
def make_header(layout):
    model=layout['model']
    meta={'SIZE':model,'REV':layout['sha'],'PARAMS':f'{layout["params"]/1e9:.2f}',
          'FILE':layout['filename'],'GB':f'{layout["htmlBytes"]/1e9:.2f}','VOCAB':f'{layout["vocab"]:,}'}
    def expand(s):
        for k,v in meta.items():s=s.replace('{{'+k+'}}',v)
        return s
    notices=expand('\n\n'.join((ROOT/path).read_text() for path in [
        'docs/CREDITS.txt','docs/Apache-2.0.txt','LICENSE','docs/hash-wasm-LICENSE.txt','docs/sha256-NOTICE.txt']))
    assert sha(ROOT/'docs/Apache-2.0.txt')==sha(ROOT/'models'/model/'LICENSE')
    crypto=ROOT/'vendor/sha256.umd.min.js'
    if sha(crypto)!='ed7f5896b41aba98909ab143264c5b2ae5c81abf2e47f08dd2d1c0d02ce623de':
        raise ValueError('Unexpected hash-wasm bundle')
    scripts=['tokenizer.js','kernels.js','engine.js','cpu.js','ui.js','entropy.js','loader.js','hosted.js']
    js=crypto.read_text()+';\n'+'\n'.join((SRC/name).read_text() for name in scripts)
    for name in ['dot','portable','rans']:
        artifact=CACHE/('test' if name=='rans' else model)/(name+'.wasm')
        js=js.replace('{{'+name.upper()+'_WASM}}',base64.b64encode(artifact.read_bytes()).decode('ascii'))
    if '</script' in js.lower():raise ValueError('script terminator')
    spec=json.dumps(layout,separators=(',',':'))
    js='"use strict";\nconst LAYOUT = '+spec+';\n'+js.encode('ascii','backslashreplace').decode()
    doc=expand((SRC/'shell.html').read_text()).replace('{{CSS}}',(SRC/'style.css').read_text())
    doc=doc.replace('{{NOTICES}}',html.escape(notices)).replace('{{JS}}',js)
    assert not re.search(r'\{\{[A-Z_]{2,}\}\}',doc)
    header=doc.encode('ascii','xmlcharrefreplace')
    length=layout['headerBytes']
    if len(header)+8>length:raise ValueError(('Header overflow',len(header)))
    return header+b'<!--'+b' '*(length-len(header)-8)+b'-->\n'

def assemble(folder):
    cache=CACHE/folder
    layout=json.loads((cache/'layout.json').read_text())
    payload=cache/'payload.bin'
    assert payload.stat().st_size==layout['htmlBytes']
    layout['filename']=f'Pico-Pro-{folder}.html'
    header=make_header(layout)
    target=ROOT/'dist'/layout['filename']
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        name=Path(stage)/'build'
        if sys.platform!='darwin' or subprocess.run(['/bin/cp','-c',payload,name]).returncode:
            shutil.copyfile(payload,name)
        with name.open('r+b') as f:f.write(header)
        os.replace(name,target)
    proof=dict(file=target.name,fileBytes=target.stat().st_size,fileSHA256=sha(target),model=layout['model'],
               decodedBytes=layout['bytes'],vocabulary=layout['vocab'],parameters=layout['params'],
               sourceRevision=layout['sha'],quantSHA256=layout['quantSHA'])
    (cache/'integrity.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(proof)
if __name__=='__main__':assemble(sys.argv[1])

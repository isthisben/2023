"""Load only the text stack of the pinned, original Qwen BF16 checkpoint."""
from pathlib import Path
import hashlib, json, mmap, struct
import numpy as np
from download import verify
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.cache'
SPECIAL=(248044,248045,248046,248068,248069)
ASSISTANT=74455

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def config(size,vocab=None):
    assert size in ('4B','9B')
    root=ROOT/'models'/size
    d=json.loads((root/'config.json').read_text())
    c=d['text_config']
    assert c['num_hidden_layers']==32 and c['head_dim']==256 and c['num_attention_heads']==16
    assert c['linear_num_value_heads']==32 and c['linear_num_key_heads']==16
    assert c['num_key_value_heads']==4 and c['full_attention_interval']==4
    assert c['rope_parameters']['rope_theta']==10000000 and c['rope_parameters']['partial_rotary_factor']==0.25
    return dict(model=size,dim=c['hidden_size'],width=c['intermediate_size'],tied=d['tie_word_embeddings'],
                vocab=vocab or (98304 if size=='4B' else 81920),group=64,context=4096)

def vocab_plan(n):
    # The longest contiguous, topologically sorted merge prefix ends at 99654.
    # Preserve the CD template convention by moving "assistant" just before the controls.
    assert ASSISTANT+6<n<=99655 and n%1024==0
    return np.array([i for i in range(n-5) if i!=ASSISTANT]+[ASSISTANT,*SPECIAL],dtype='<u4')

def trimmed_tokenizer(path,rows):
    data=json.loads(path.read_bytes())
    original=data['model']['vocab']
    assert original['assistant']==ASSISTANT and original['user']==846 and len(original)==248044
    rev={i:s for s,i in original.items()}
    new={rev[int(i)]:j for j,i in enumerate(rows[:-5])}
    data['model']['vocab']=new
    merges=[]
    for p in data['model']['merges']:
        a,b=p if isinstance(p,list) else p.split(' ')
        if a+b not in new:continue
        assert a in new and b in new
        merges.append(p)
    assert len(merges)+256==len(new)
    data['model']['merges']=merges
    added={e['id']:e for e in data['added_tokens']}
    data['added_tokens']=[{**added[i],'id':len(new)+j} for j,i in enumerate(SPECIAL)]
    return data

def tokenizer(path,rows):
    desc=trimmed_tokenizer(path,rows)
    vocab=desc['model']['vocab']
    assert desc['normalizer']=={'type':'NFC'}
    byte_order=[*range(33,127),*range(161,173),*range(174,256)]
    char_map={chr(i):i for i in byte_order}
    for j,i in enumerate(sorted(set(range(256))-set(byte_order))):char_map[chr(256+j)]=i
    strings=[None]*len(rows)
    for token,tid in vocab.items():strings[tid]=bytes(char_map[c] for c in token)
    for token in desc['added_tokens']:strings[token['id']]=token['content'].encode()
    assert all(strings)
    pairs=(s.split(' ') if isinstance(s,str) else s for s in desc['model']['merges'])
    merges=np.array([(vocab[a],vocab[b],vocab[a+b]) for a,b in pairs],'<u4')
    offsets=np.cumsum([0]+[len(s) for s in strings],dtype='<u4')
    return b''.join([struct.pack('<II',len(rows),len(merges)),offsets.tobytes(),merges.tobytes(),b''.join(strings)])

class Source:
    def __init__(self,size,check=True):
        self.size=size
        self.root=ROOT/'models'/size
        self.lock=json.loads((ROOT/'scripts'/f'{size}.lock.json').read_bytes())
        self.mapping={}
        self.buffers=[]
        self.params=0
        for name,spec in self.lock['files'].items():
            file=self.root/name
            if check and not verify(file,spec):raise ValueError('Incorrect or incomplete file: '+str(file))
            if not name.endswith('.safetensors'):continue
            with file.open('rb') as f:
                data=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
            self.buffers.append(data)
            header_end=8+struct.unpack_from('<Q',data)[0]
            assert header_end<1<<24
            for key,entry in json.loads(data[8:header_end]).items():
                if key=='__metadata__' or key.startswith(('model.visual.','mtp.')):continue
                assert key.startswith('model.language_model.') or key=='lm_head.weight',key
                key=key.removeprefix('model.language_model.')
                assert key not in self.mapping and entry['dtype'] in ('BF16','F32'),(key,entry)
                left,right=entry['data_offsets']
                array=np.ndarray(entry['shape'],'<u2' if entry['dtype']=='BF16' else '<f4',data,header_end+left)
                assert array.nbytes==right-left
                self.mapping[key]=array
                self.params+=array.size
        self.used=set()

    def tensor(self,key,rows=slice(None)):
        self.used.add(key)
        a=self.mapping[key][rows]
        if a.dtype==np.uint16:a=(a.astype('<u4')<<16).view('<f4')
        if key=='norm.weight' or key.endswith(('.input_layernorm.weight','.post_attention_layernorm.weight','.q_norm.weight','.k_norm.weight')):
            a=a+np.float32(1)
        return a

    def layer(self,i):
        prefix=f'layers.{i}.'
        return {name[len(prefix):]:self.tensor(name) for name in self.mapping if name.startswith(prefix)}

def layer_names(i):
    if i%4==3:
        att='self_attn.'
        small=('q_norm.weight','k_norm.weight')
        qkv=('q_proj','k_proj','v_proj')
        out='o_proj'
    else:
        att='linear_attn.'
        small=('norm.weight','A_log','dt_bias','conv1d.weight')
        qkv=('in_proj_qkv','in_proj_z')
        out='out_proj'
    return (['input_layernorm.weight','post_attention_layernorm.weight']+[att+k for k in small],
            dict(proj=[att+k+'.weight' for k in qkv],out=[att+out+'.weight'],
                 gate=['mlp.gate_proj.weight','mlp.up_proj.weight'],down=['mlp.down_proj.weight']))

def read_matrix(path,n,d,group=64):
    a=np.memmap(path,mode='r',dtype='u1')
    assert a.size==n*d//2+n*d//group*2,(path,n,d,a.size)
    w=a[:n*d//2].reshape(n,d//2)
    s=a[n*d//2:].view('<f2').reshape(n,d//group)
    return w,s

def dequant(w,s,group=64):
    vals=np.stack([w&15,w>>4],axis=-1).reshape(len(w),-1,group)
    return ((vals.astype(np.float32)-8)*s[:,:,None]).reshape(len(w),-1)

"""Build the launch notes exclusively from validated browser runs and frozen score receipts."""
import hashlib,json,sys,zipfile,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'test'))
from scoreboard import latest,save
from freeze import load,sha
from prompts import BASE
from verify_release import verify
DEST=ROOT/'release'
URL='https://arxiv.org/pdf/2303.08774v1'
SOURCES=dict(mmlu='https://huggingface.co/datasets/cais/mmlu',hella='https://huggingface.co/datasets/Rowan/hellaswag',
  arc='https://huggingface.co/datasets/allenai/ai2_arc',wino='https://huggingface.co/datasets/allenai/winogrande',
  human='https://github.com/openai/human-eval',drop='https://allenai.org/data/drop',gsm='https://github.com/openai/grade-school-math')
URLS={'4B':'https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
      '9B':'https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a'}
def atomic(name,text):
    target=DEST/name
    tmp=target.with_suffix('.writing')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(target)
def read_device(size):
    d=ROOT/'results'/size/'devices'
    mac=load(d/'mac.json')
    phone=load(d/'android.json') if (d/'android.json').exists() else None
    proof=load(ROOT/'results'/size/'integrity.json')
    assert mac['offline'] and mac['fileSHA']==proof['fileSHA256']
    if phone:assert phone['offline'] and phone['fileSHA']==proof['fileSHA256'] and phone['emulated']
    return dict(mac=mac,android=phone)
def signed(g):
    return ('+' if g>0 else '')+f'{g:.1f}'.replace('-','−')
def join_words(words):
    words=list(words)
    if len(words)<3:return ' and '.join(words)
    return ', '.join(words[:-1])+', and '+words[-1]
def policy_text(results):
    hella=results['hella']['style']
    wino=results['wino']['style']
    terms=[]
    if hella=='balanced':terms.append('HellaSwag used ten demonstrations spanning both source genres and asked for the authentic continuation.')
    else:terms.append('HellaSwag used the first ten training examples.')
    if wino=='swap':terms.append('WinoGrande used two passes per question, once in each option order, and summed the aligned letter logits. Each pass had five examples.')
    elif wino=='paired':terms.append('WinoGrande presented both completed sentences and asked which one made sense.')
    else:terms.append('WinoGrande used the original blank and the two options in source order.')
    return ' '.join(terms)

def development_notes(data):
    lines=['## Development checks','',
        'These experiments used training or validation data reserved for development. They do not contribute to any of the seven scores. The file names identify their source checkpoints. Both omit the vision and auxiliary prediction components, keep all 32 text layers and use a smaller English-oriented vocabulary with byte fallback.','',
        '| Edition | Vocabulary | Bits per retained parameter, entire file | Source precision | Nearest 4-bit | Calibrated 4-bit |',
        '|---|---:|---:|---:|---:|---:|']
    for size,info in data.items():
        root=ROOT/'results'/size
        meta=load(root/'accounting.json')
        proof=info['artifact']
        assert meta['fileSHA']==proof['fileSHA256'] and meta['parameters']==proof['parameters']
        quality=[load(root/('quality-'+v+'.json')) for v in ('source','nearest','calibrated')]
        assert len({q['idSHA256'] for q in quality})==1
        assert all(q['predictions']==3072 and q['vocab']==proof['vocabulary'] for q in quality)
        lines.append(f"| {size} | {proof['vocabulary']:,} | {meta['storedBitsPerParameter']:.3f} | "+
                ' | '.join(f"{q['perplexity']:.3f}" for q in quality)+' |')
    lines+=['','The last three columns are perplexity on 3,072 [WikiText-2 validation](https://huggingface.co/datasets/Salesforce/wikitext) predictions per edition. Lower is better. Compare within a row only. Each source reference uses the same reduced vocabulary and token sequence as its two quantized variants. The calibrated build used activation statistics and rounding-error feedback. All HTML overhead, including scales, the app and tokenizer, counts toward the bits-per-parameter figure.','']
    selection=load(ROOT/'results/selection.json')
    assert selection['wino']['selected']=='swap' and selection['hella']['selected']=='balanced'
    w,h=(selection[t]['candidates'] for t in ('wino','hella'))
    def n(d,k):return d[k]['confirm']['correct']
    small={style:load(ROOT/'results/4B/confirm'/('wino-'+style+'.128.json')) for style in ('direct','swap')}
    lines.extend([f"On 128 disjoint WinoGrande training questions, the larger file answered {n(w,'direct')} correctly in source order, {n(w,'paired')} with two completed sentences, and {n(w,'swap')} with both option orders. On the same training check the smaller file went from {small['direct']['sumOfCredits']:.0f} to {small['swap']['sumOfCredits']:.0f} with the second order. On 128 HellaSwag training questions, the larger file answered {n(h,'direct')} correctly with the initial demonstrations and {n(h,'balanced')} with examples from both genres. The extra correct answer in that comparison is weak evidence on its own. Both files used the same settings selected on the larger file.",''])
    return lines
def verdict(data):
    main=data['9B'];r=main['results']
    assert main['questions']==16210 and main['wins']==6 and r['wino']['outcome']=='loss'
    return ('Pico Pro fits in one 3.75 GB HTML file and runs offline. On a Mac, it scored above GPT-3.5’s published March 2023 figures on six of seven benchmarks. '
            'WinoGrande was the loss, at 72.1% versus 81.6%. Four public splits were complete. MMLU and HellaSwag used 2,048 questions each, and DROP used 8,192. '
            'The comparison uses different prompts, ranks the offered letters on multiple choice and tests both WinoGrande answer orders. OpenAI used a private HellaSwag holdout, so its score and this public validation result are not directly comparable.')
def extra_table(info):
    if not info:return []
    n=info['count']
    lines=['## Separate experiment with Think','',
        f"After the first 200 results on each task, we chose the two commonsense benchmarks for a follow-up on the 9B file. We locked the procedure before any further grades. Each row below compares the **same {n} previously ungraded questions** with and without a draft. These samples exclude the first 200 and overlap the later complete primary runs. They do not change the seven-task totals.",'',
        '| Task | No draft | Think | Gap | Gained | Lost | Draft tokens per view | Direct restarts |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in ('wino','hella'):
        s=info['results'][k]
        a=s['directCorrect'];b=s['sumOfCredits']
        lines.append(f"| {s['name']} | {100*a/n:.1f} ({a}/{n}) | {100*b/n:.1f} ({b}/{n}) | {signed(100*(b-a)/n)} | {s['gained']} | {s['lost']} | {s['thoughts']/s['views']:.1f} | {s['restarts']:,} / {s['views']:,} |")
    lines+=['','Only the thinking template changed. WinoGrande kept both option orders. A view is one prompt in one order. Each view had up to 768 greedy draft tokens before a direct restart. Gained and lost count questions that switched from wrong to right and right to wrong. The gap uses the unrounded paired percentages. The evidence includes the extra protocol and item-level comparisons.','']
    return lines

def generation_notes(data):
    rows=['| Edition | HumanEval passed | Code outputs at 768 tokens | GSM8K correct | Valid GSM8K markers | DROP exact matches |',
          '|---|---:|---:|---:|---:|---:|']
    for size,info in data.items():
        h,g,d=(info['results'][task] for task in ('human','gsm','drop'))
        assert h['sumOfCredits']==h['diagnostics']['pass'] and h['limit']==768
        rows.append(f"| {size} | {int(h['sumOfCredits']):,} / {h['count']:,} | {h['atLimit']:,} | {int(g['sumOfCredits']):,} / {g['count']:,} | {g['diagnostics']['validStrict']:,} / {g['count']:,} | {d['diagnostics']['exactMatches']:,} / {d['count']:,} |")
    return rows+['','GSM8K had a 512-token answer limit and DROP had 96. DROP exact matches are a diagnostic alongside the primary span F1. Outputs at the length limit were graded as produced. Every answer in a completed sample counted.','']

def markdown(data,devices,supplement=None,asof=None):
    main=data['9B'];r=main['results']
    state='Final scorecard · Includes fixed samples'
    lines=['# Pico Pro | Results and sources','',f"{state} · {asof or 'local run'}",'', '**Suggested launch wording**','',verdict(data),'',
      '## Seven benchmarks','',
      f"Reference scores and demonstration counts come from [OpenAI’s GPT-4 Technical Report, March 2023, Table 2]({URL}#page=7). Higher is better. DROP reports F1 × 100, HumanEval reports pass@1 in percent, and the other rows report accuracy in percent. All gaps are in points. A count in parentheses is the number of questions scored.",'']
    titles=['Benchmark','Shots','GPT-3.5']
    for size in data:titles.extend([f'Pico {size} (n)','Gap'])
    lines.extend(['| '+' | '.join(titles)+' |','|---|'+'---:|'*(len(titles)-1)])
    for task,ref in BASE.items():
        cells=[f"[{ref['name']}]({SOURCES[task]})",str(ref['shots']),f"{ref['baseline']:.1f}"]
        for size,v in data.items():
            row=v['results'][task]
            mark='' if row['full'] else '†'
            cells.extend([f"{row['display']:.1f} ({row['count']:,}){mark}",signed(row['pointGap'])])
        lines.append('| '+' | '.join(cells)+' |')
    lines.append('')
    for size,v in data.items():
        full=v['fullSplits'];sampled_count=7-full
        coverage=join_words(([f"{full} complete split"+('s' if full!=1 else '')] if full else [])+
                    ([f"{sampled_count} fixed sample"+('s' if sampled_count!=1 else '')] if sampled_count else []))
        lines.append(f"- **Pico Pro {size}** · {v['wins']} above, {v['ties']} tied, {v['losses']} below. {v['questions']:,} questions across {coverage}.")
    lines.append('')
    all_drop=load(ROOT/'results/9B/saved-drop.json')
    assert all_drop['count']==8478 and all_drop['completedStage']==r['drop']['count']==8192
    assert round(all_drop['f1'],1)==r['drop']['display']==66.8
    lines.extend(['**WinoGrande was the only 9B loss.** The 9B file scored 72.1% against 81.6%, a gap of −9.5 points across all 1,267 public validation items. The 4B file scored 67.5% on its 200-item sample. Its other losses were MMLU and HellaSwag.','',
      '**Saved answers and counted answers.** All 16,496 saved 9B answers were graded. The table counts 16,210 under the predeclared rule that only finished stages qualify. DROP stopped at 8,478 of 9,536. Its last completed sample was 8,192. Including the 286 additional answers gives 66.7794 F1, also 66.8 when rounded. Those last answers belong to an incomplete, source-ordered batch. The table counts all 1,364 saved 4B answers.','',
      '**How much the gap means.** The HellaSwag lead is 0.9 points. Its sampling interval includes the historical 85.5, and the evaluation sets differ. The six higher point scores support a qualified historical comparison, not a general claim of superiority.',''])
    sampled=[(s,d) for s,v in data.items() for d in v['results'].values() if not d['full']]
    if sampled:
        lines.extend(['† A fixed sample of a larger split. Approximate 95% intervals below address sampling within the public split only. They do not measure other evaluation differences. The order and stage boundaries were fixed in advance.','',
          '| Edition | Sample | Coverage | Approx. 95% interval |','|---|---|---:|---:|'])
        for s,d in sampled:
            a,b=d['approx95']
            lines.append(f"| {s} | {d['name']} | {d['count']:,} / {d['population']:,} | {a:.1f}–{b:.1f} |")
        lines.append('')
    lines.extend([f"[Table 11]({URL}#page=31) identifies OpenAI’s HellaSwag holdout as private. These runs use public validation for HellaSwag and WinoGrande, the original development archive for DROP, and test splits for MMLU, ARC-Challenge, HumanEval and GSM8K. Scores are compared at the paper’s one-decimal precision. A narrow point lead does not establish a reliable advantage on unseen questions.",'',
      '## How the files were measured','',
      '| Source model | Bytes | Parameters retained | Mac tok/s | Android emulator tok/s |','|---|---:|---:|---:|---:|'])
    for size,v in data.items():
        proof=v['artifact'];mac=devices[size]['mac'];phone=devices[size]['android']
        android=f"{phone['moon']['medianTPS']:.3f}" if phone else 'No completed run'
        lines.append(f"| [Qwen3.5-{size}]({URLS[size]}) | {proof['fileBytes']:,} | {proof['parameters']:,} | {mac['moon']['medianTPS']:.3f} | {android} |")
    lines.extend(['','The timing prompt was “Why does the Moon have phases? One short sentence.” The chat UI used normal sampling, with Think off. Decode speed is the number of tokens after the first divided by time from first to last token. Loading and prompt processing are excluded. Both files include all model weights, a compact tokenizer, WebGPU and WebAssembly engines, a 4,096-token context and the required notices.',''])
    for size in data:
        mac=devices[size]['mac'];phone=devices[size]['android'];m=mac['moon']
        line=f"- **{size} on Mac** · WebGPU in offline Chrome {mac['chrome']} on an Apple M5 Pro with 48 GiB. Three fresh profiles gave {m['minTPS']:.2f}–{m['maxTPS']:.2f} tok/s. Median ready time was {m['medianLoadMs']/1000:.2f} s and median time to the first token after submission was {m['medianFirstMs']:.0f} ms. A second, longer question gave a median {mac['greenhouse']['medianTPS']:.2f} tok/s."
        lines.append(line)
        if phone:
            guest=phone['device'];stats=phone['moon'];sample=stats['runs'][0]
            lines.append(f"- **{size} on the Android emulator** · One {sample['tokens']}-token reply in Chrome {guest['chrome'].removeprefix('versionName=')} on an ARM64 Android {guest['android']} Pixel 6 profile with {guest['configuredMiB']/1024:g} GiB. {stats['medianLoadMs']/1000:.2f} s to load and {stats['medianFirstMs']/1000:.2f} s to the first token. The file opened through Files with airplane mode on and Wi-Fi off. Backend was {('WebAssembly SIMD' if phone['engine']=='wasm' else 'WebGPU')}.")
    lines.extend(['','On 1 January 2027, both delivered copies were hash-verified and reopened from Downloads in fresh offline Chrome profiles. Each finished loading via WebGPU, returned “OK” to a short chat check and made zero HTTP requests. See the two reopened.json receipts in the evidence bundle.'])
    lines.extend(['','Emulation runs on the Mac. It establishes local file loading and one reply on the tested guest. It cannot establish physical phone speed or certify support for other devices. The benchmark columns use the Mac GPU. The CPU path also quantizes activations and can give different answers.','',
      '### A chat failure worth knowing about','',
      'The ordinary chat UI samples replies. In an interaction test we asked how many games nine teams play if each pair meets once, then interrupted Think using **Answer now**. The restart completed, but the larger file answered 45 in both runs and the smaller file answered 18 in one. The correct answer is 36. The other small-file response took 276 tokens despite the request for a number. The evidence includes these failures. They are separate from the fixed benchmark runs.','',
      '## What counts as an answer','',
      'Each column comes from a single identified HTML file running locally in a fresh sandboxed Chrome process with network access blocked. The runner used the file’s model, tokenizer and greedy decoding. Chat normally samples. No retrieval, fine-tuning on the tasks, calculator, external model, browser lookup or Think draft was used in the primary evaluation.','',
      'All four multiple-choice tasks use the highest next-token logit among the offered letters. '+policy_text(r)+' This differs from freely generating an arbitrary token. The ordinary first token and unrotated answer are also recorded.','',
      '| Edition | Task | Primary | First view, letters only | First free token | Valid free letters |','|---|---|---:|---:|---:|---:|'])
    for size,v in data.items():
        for key in ('mmlu','hella','arc','wino'):
            d=v['results'][key];q=d['diagnostics'];n=d['count']
            lines.append(f"| {size} | {d['name']} | {d['display']:.1f} | {100*q['firstConstrainedCorrect']/n:.1f} | {100*q['firstFreeCorrect']/n:.1f} | {q['validFree']:,} / {n:,} |")
    lines.extend(['',
      'The first free token is a diagnostic. It counts only a single emitted option letter, so a response starting with a word or whitespace can fail even if a longer generated answer would eventually be correct. The primary method ranks all available letters without reading the correct label. The external evaluation harness applies the answer constraints and alternative order. Ordinary chat does neither.','',
      'GSM8K used five worked examples and the [OpenAI marked-number rule](https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py). HumanEval used one greedy completion per problem with no repairs, run in a fresh resource-limited Python WASI guest against the [original tests](https://github.com/openai/human-eval). All 164 canonical solutions passed and the negative control failed. DROP uses [the original archive](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip) and [number-aware span F1](https://github.com/allenai/allennlp-models/blob/main/allennlp_models/rc/tools/drop.py). It scores the entire short response.','',
      'The shot counts match Table 2. OpenAI’s exact prompt text and execution settings are unavailable. We chose the WinoGrande and HellaSwag settings on disjoint training examples. Before scoring, we replaced five MMLU demonstration questions that occurred in another subject’s test split and excluded 12 shared DROP passages from the training pool. Every evaluation question remained eligible. The compression calibration used WikiText-2 training prose and synthetic conversations. No matching 13-word fragments were found in the eligible public evaluation fields. Shorter matches and original pretraining overlap remain possible.','',
      *generation_notes(data),*extra_table(supplement),*development_notes(data),'## Audit trail','',
      'The [evidence bundle](Evidence.zip) contains the model and protocol hashes, locked data revisions, run receipts, exact numerators, per-item credits and answer digests, timing receipts, licensing and source code. It includes the output token IDs and offered-letter logits for independent regrading. Generated Python is stored only as token numbers. It omits benchmark prompts, upstream weights and browser profiles. The two HTML files work on their own.','',
      'After extracting the ZIP, run `python3 scripts/verify_release.py` from its root using Python 3.11 or newer. This independently recomputes all fourteen scores and the timing medians from the receipts. Give it the folder containing the two HTML files as an optional argument to verify their hashes. Repeating inference requires the steps in `docs/reproduce.md`.',''])
    return '\n'.join(lines)

def sources():
    for file in ('README.md','LICENSE','requirements.txt','package.json','package-lock.json'):
        yield ROOT/file
    for name in ('scripts','src','test','docs','vendor','results'):
        for path in sorted((ROOT/name).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.name.startswith('.'):
                continue
            assert not path.is_symlink() and path.resolve().is_relative_to(ROOT/name)
            assert path.suffix in {'.mjs','.py','.sh','.json','.txt','.js','.c','.md','.html','.css','.csv'},path
            # The bundle includes reviewed source and score receipts, never caches or profiles.
            if name=='results':assert path.suffix in {'.json','.csv'}
            assert path.stat().st_size < 8_000_000,path
            yield path

def evidence(report):
    dest=DEST/'Evidence.zip'
    tmp=DEST/'Evidence.writing'
    items={str(p.relative_to(ROOT)):p.read_bytes() for p in sources()}
    for name in ('Results.json','Scores and sources.md','Open Pico Pro.md','SHA256SUMS.txt'):
        items[name]=(DEST/name).read_bytes()
    items['results/wasi-check.json']=(ROOT/'.cache/bench/wasi-check.json').read_bytes()
    experiments=dict(report['editions'])
    if report['supplement']:experiments['9B-think']=report['supplement']
    for size,summary in experiments.items():
        if size in report['editions']:
            for path in ('mac/home-1.png','mac/chat-1.png','android/local-reply.png'):
                items['screenshots/'+size+'/'+path]=(ROOT/'artifacts'/size/path).read_bytes()
        subprocess.run(['node','test/trace.mjs','pack',size],cwd=ROOT,check=True,timeout=240)
        for task,d in summary['results'].items():
            path=f"tokens/{size}/{task}-{d['style']}.{d['count']}.json"
            items[path]=(ROOT/'.cache/evidence'/path).read_bytes()
            assert b'"answer":"' not in items[path]
        lock=load(ROOT/'results'/size/'protocol-lock.json')
        for path,expected in lock['files'].items():assert hashlib.sha256(items[path]).hexdigest()==expected
        assert json.loads(items['results/'+size+'/summary.json'])==summary
    hashes={path:hashlib.sha256(data).hexdigest() for path,data in items.items()}
    items['EVIDENCE-SHA256.txt']=''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())).encode()
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path,data in sorted(items.items()):
            assert not path.startswith('/') and '..' not in Path(path).parts
            assert str(Path.home()).encode() not in data,path
            z.writestr(path,data)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist())==set(items)
        for path,expected in hashes.items():assert hashlib.sha256(z.read(path)).hexdigest()==expected
    tmp.replace(dest)
    print(len(items),'files in evidence bundle,',dest.stat().st_size,'bytes',sha(dest))

def main():
    assert __debug__ and sys.argv[1:] in ([],['9B','4B'])
    DEST.mkdir(exist_ok=True)
    sizes=('9B','4B')
    data={size:latest(size) for size in sizes}
    for size,info in data.items():save(size,info)
    devices={size:read_device(size) for size in sizes}
    assert devices['4B']['android'] and devices['4B']['android']['emulated']
    extra=ROOT/'results/9B-think/summary.json'
    supplement=load(extra) if extra.exists() else None
    report=dict(asOfUTC=datetime.now(timezone.utc).isoformat(timespec='seconds'),supplement=supplement,
        reference=load(ROOT/'docs/baselines.json'),sourceLinks=SOURCES,checkpoints=URLS,
        verdict=verdict(data),editions=data,devices=devices,savedDrop=load(ROOT/'results/9B/saved-drop.json'),savedAnswers={'9B':16496,'4B':1364})
    verify(report,ROOT/'dist')
    for size,info in data.items():
        art=info['artifact']
        assert (art['fileSHA256']+'  '+art['file']) in (DEST/'SHA256SUMS.txt').read_text().splitlines()
    atomic('Scores and sources.md',markdown(data,devices,supplement,report['asOfUTC'].replace('T',' ').replace('+00:00',' UTC')))
    atomic('Results.json',json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    evidence(report)
    files=['Open Pico Pro.md','SHA256SUMS.txt','Scores and sources.md','Results.json','Evidence.zip']
    atomic('REPORT-SHA256.txt',''.join(sha(DEST/name)+'  '+name+'\n' for name in files))
    print(verdict(data))

if __name__=='__main__':main()

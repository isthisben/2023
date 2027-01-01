"""Independent outcome scoring. No model or sampling code in this module."""
from decimal import Decimal
import re
import string
import numpy as np
from scipy.optimize import linear_sum_assignment

# Ignore thousands separators but do not match substrings inside a word.
NUMBER=re.compile(r"(?<![\w.])[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![\w])")

def choice_letter(text,options):
    """Only grade an unambiguous letter on the final nonempty line."""
    if not text.strip():return None
    lines=[re.sub(r"[*_`]", "", s).strip() for s in text.strip().splitlines()]
    grammar=re.compile(r"(?:(?i:answer|final answer)\s*:\s*)?(?:\(([A-E])\)|([A-E])\)?)\.?")
    def candidate(line):
        hit=grammar.fullmatch(line)
        return (hit[1] or hit[2]) if hit else None
    final=candidate(lines[-1])
    if final and final in options and all(candidate(line) in (None,final) for line in lines):
        return final
    return None

def gsm_strict(text):
    # OpenAI's released grade-school-math parser compares the captured
    # text after comma removal. A missing marker is an invalid answer.
    found=re.search(r"#### (\-?[0-9\.\,]+)",text)
    return found[1].strip().replace(",","") if found else None

def final_number(text):
    matches=NUMBER.findall(text)
    return Decimal(matches[-1].replace(",","")) if matches else None

def marked_number(text):
    match=re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)",text)
    if not match or not re.search(r"\d",match[1]):
        return None
    return Decimal(match[1].replace(",",""))

def is_numeric(token):
    try:
        float(token)
        return True
    except ValueError:
        return False

# Follow Dua et al.'s official DROP evaluation rules. This scorer was
# implemented independently. The reference link and attribution are in
# docs/protocol.md. Keep the token set, numeric gate and per-answer rounding.
def normalize(text):
    parts=[]
    for token in re.split(" |-",text.lower()):
        if not is_numeric(token):
            token=token.translate(str.maketrans("","",string.punctuation))
        if is_numeric(token):
            token=str(float(token))
        parts.extend(re.sub(r"\b(a|an|the)\b"," ",token).split())
    return " ".join(parts)

def overlap(predicted,gold):
    required={v for v in gold if is_numeric(v)}
    if required and not required.intersection(predicted):
        return 0.0
    common=len(predicted & gold)
    precision=common/len(predicted) if predicted else 1.0
    recall=common/len(gold) if gold else 1.0
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0

def drop_metrics(predictions,reference):
    p=[normalize(s) for s in predictions]
    g=[normalize(s) for s in reference]
    exact=int(len(p)==len(g) and set(p)==set(g))
    psets=[set(s.split()) for s in p]
    gsets=[set(s.split()) for s in g]
    scores=np.array([[overlap(a,b) for a in psets] for b in gsets])
    rows,cols=linear_sum_assignment(-scores)
    aligned=np.zeros(max(len(p),len(g)))
    aligned[rows]=scores[rows,cols]
    return exact,float(round(np.mean(aligned),2))

def drop_score(answer,references):
    parts=[s.strip() for s in answer.split("|") if s.strip()]
    if not parts:
        return 0,0.0
    scores=[drop_metrics(parts,ref) for ref in references if ref and ref[0].strip()]
    if not scores:
        return 0,0.0
    return max(a for a,b in scores),max(b for a,b in scores)

if __name__=="__main__":
    assert choice_letter("A reason.\n**Answer: D**","ABCD")=="D"
    assert choice_letter("A or B","AB") is None
    assert choice_letter("Answer: A or B","AB") is None
    assert choice_letter("Answer: B\nAnswer: C","AB") is None
    assert choice_letter("Answer: A\nAnswer: B","AB") is None
    assert choice_letter("A\nB","AB") is None
    assert choice_letter("(A)\n(B)","AB") is None
    assert choice_letter("Answer: (B)\nB","AB")=="B"
    assert choice_letter("Answer: (B).","ABC")=="B"
    assert choice_letter("The letter is B","AB") is None
    assert choice_letter("","AB") is None
    assert gsm_strict("First line\n#### -1,200")=="-1200"
    assert gsm_strict("The answer is 45.") is None
    assert final_number("12 / 6 = 2.\n#### 2")==2
    assert final_number("net: -1,205.00 USD") == -1205
    assert final_number("I am not sure.") is None
    assert marked_number("#### 1,201.")==1201
    assert marked_number("1201") is None
    assert drop_score("the 23-yard line",[["23 yard line"]])==(1,1.0)
    assert drop_score("Bengals 21",[["Bengals 20"]])==(0,0.0)
    assert drop_score("Ohio | New York",[["New York","Ohio"]])==(1,1.0)
    assert drop_score("New York",[["New York","Ohio"]])==(0,.5)
    assert drop_score("red blue",[["red"],["green"]])==(0,.67)
    assert drop_score("The 2016 election",[["2016"]])==(0,.67)
    assert drop_score("Pacific",[["Atlantic"],["Pacific"]])==(1,1.0)
    assert drop_score("16",[["16.0"]])==(1,1.0)
    print("GSM8K and DROP metric controls passed.")

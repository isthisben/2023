"""Independent calibration of instruction and code paths.

All questions below are generated from small templates or the WikiText-2
training partition. No evaluation problem or evaluation key is a build input.
"""
from pathlib import Path
import sys
import time
import random
from corpus import corpus

def samples():
    rng=random.Random(99503)
    prose=[s for s in corpus("train") if 370<len(s)<940]
    rng.shuffle(prose)
    for i in range(160):
        a,b,c=rng.sample(range(3,56),3)
        kind=i%8
        if kind==0 or kind==1:
            qs=[]
            for _ in range(2 if kind==0 else 8):
                x,y=rng.sample(range(4,47),2)
                vals=[x+y,x-y,x*y,x*y+y];rng.shuffle(vals)
                q=f"What is {x} plus {y}?\n"+"\n".join(f"{letter}. {v}" for letter,v in zip("ABCD",vals))
                qs.append((q,"ABCD"[vals.index(x+y)]))
            q="Choose the correct option. Respond to the last question with the letter only.\n\n"
            q+="".join(f"{s}\nAnswer: {v}\n\n" for s,v in qs[:-1])+qs[-1][0]+"\nAnswer:"
            answer=qs[-1][1]
        elif kind==2:
            q=f"The store has {a} crates of {b} apples and buys {c} more apples. How many apples are there now? Explain then give the number."
            answer=f"There were {a} × {b} = {a*b} apples. Adding {c} gives {a*b+c}.\n#### {a*b+c}"
        elif kind==3:
            q="Return only the Python definition and implementation. Write a function that counts the number of items divisible by "+str(a)+"."
            answer=f"```python\ndef count_multiples(values: list[int]) -> int:\n    return sum(1 for n in values if n % {a} == 0)\n```"
        elif kind==4:
            q="Give a short answer. Which number is larger?\nA. "+str(a)+"\nB. "+str(b)+"\nAnswer:"
            answer="A" if a>b else "B"
        elif kind==5:
            q="Write a very short story about a little robot that lost its way. Use "+str(a)+" words."
            answer="A lost robot followed a trail of screws into a workshop. They were the ones it had dropped on its way out."
        elif kind==6:
            q="Return only the first sentence of this paragraph.\n\n"+prose[i]
            answer=prose[i].split(". ")[0]+"."
        else:
            q="Extract the last three words. Give just these words.\n\n"+prose[i]
            answer=" ".join(prose[i].split()[-3:])
        prefix="<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n"
        if i%3:prefix+="\n</think>\n\n"
        else:prefix+="I need to check the details first. The wording matters here, so I'll check the requested format.\n</think>\n\n"
        yield prefix,answer+"<|im_end|>\n"


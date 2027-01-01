"""Freeze generation prompts. No test gold, unit tests or solutions in these files."""
import hashlib
import json
import re
import urllib.request
from zipfile import ZipFile
from datasets import dataset, CACHE

DROP_URL="https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip"
DROP_HASH="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
def drop_data(split):
    assert split in ("train","dev")
    path=CACHE/"drop_dataset.zip"
    if not path.exists():
        with urllib.request.urlopen(DROP_URL,timeout=90) as r:
            data=r.read(16<<20)
        if hashlib.sha256(data).hexdigest()!=DROP_HASH:
            raise ValueError("Invalid DROP archive")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DROP_HASH:
        raise ValueError("Invalid cached DROP archive")
    with ZipFile(path) as archive:
        return json.loads(archive.read(f"drop_dataset/drop_dataset_{split}.json"))

def spans(answer):
    if answer.get("number"):
        return [str(answer["number"])]
    if answer.get("spans"):
        return answer["spans"]
    return [" ".join(answer["date"][s] for s in ("day","month","year")).strip()]


def gsm_prompts():
    examples=dataset("gsm-train")[:5]
    intro=("Solve the last math word problem. Show your work briefly like the examples. "
           "Finish with #### followed by just the final number.\n\n")
    for row in examples:
        solution=re.sub(r"<<[^>]*>>","",row["answer"])
        intro+=f"Question: {row['question'].strip()}\nAnswer: {solution.strip()}\n\n"
    items=[]
    for i,row in enumerate(dataset("gsm-test")):
        question=row["question"].strip()
        assert all(example["question"].strip()!=question for example in examples)
        items.append(dict(id=str(i),subject="gsm",prompt="Question: "+question+"\nAnswer:"))
    return {"gsm":intro},items


def human_prompts():
    intro=("Complete the Python programming task below. Return only Python code with all needed imports "
           "and the full function implementation. Preserve the function name and signature. "
           "Do not include tests, example calls or explanations.\n\n")
    items=[dict(id=row["task_id"],subject="human",prompt=row["prompt"]) for row in dataset("human-test")]
    return {"human":intro},items

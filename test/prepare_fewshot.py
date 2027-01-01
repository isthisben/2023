"""Demonstration text and label conventions shared with the Pico CD evaluations."""
import re

LETTERS = "ABCDE"
TASKS = {
    # shots, size, groups, training split, evaluation split
    "arc": (25,1172,1,"train","test"),
    "mmlu": (5,14042,57,"dev","test"),
    "hella": (10,10042,1,"train","validation"),
    "wino": (5,1267,1,"train","validation"),
}
GUIDE = {
    "arc": "The following are multiple choice questions (with answers) about science.",
    "mmlu": "The following are multiple choice questions (with answers) about {subject}.",
    "hella": "Choose the ending that most plausibly continues the described situation.",
    "wino": "Choose the person or thing that best replaces the blank (_) in each sentence."
}
REASON = "For the last question, explain your decision in one short sentence, then put the letter on its own final line in the format 'Answer: A'."
FINAL = "Now solve this last one. Give one short reason, then a final line 'Answer: ' and the letter.\n"

def preprocess(text):
    # The HellaSwag convention used by the LM Evaluation Harness.
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def format_item(name, row):
    if name == "arc":
        choices = row["choices"]["text"]
        key = LETTERS[row["choices"]["label"].index(row["answerKey"])]
        question = row["question"]
    elif name == "mmlu":
        choices = row["choices"]
        key = LETTERS[row["answer"]]
        question = row["question"]
    elif name == "wino":
        choices = [row["option1"],row["option2"]]
        key = LETTERS[int(row["answer"])-1]
        question = row["sentence"]
    elif name == "hella":
        choices = [preprocess(text) for text in row["endings"]]
        key = LETTERS[int(row["label"])]
        question = preprocess(row["activity_label"]+": "+row["ctx_a"]+" "+row["ctx_b"].capitalize())
    else:
        raise ValueError(name)
    options = LETTERS[:len(choices)]
    assert 2 <= len(options) == len(choices) <= 5 and key in options
    body = question.strip() + "\n"
    body += "\n".join(f"{letter}. {text}" for letter, text in zip(options, choices))
    return body + "\nAnswer:", key, options

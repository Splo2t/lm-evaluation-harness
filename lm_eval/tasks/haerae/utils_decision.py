import ast
import re


def process_docs(dataset):
    """Prompt without the '### 선택지' block (the options become the answer choices); gold = index of the answer letter."""
    def _p(d):
        q = re.split(r"\n\s*###\s*선택지\s*[:：]?", d["query"])[0].rstrip() + "\n\n### 정답:"
        return {"query": q, "choices": [str(x).strip() for x in ast.literal_eval(d["options"])], "gold": "ABCDE".index(d["answer"].strip("() ").upper())}
    return dataset.map(_p)

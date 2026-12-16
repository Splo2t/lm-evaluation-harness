def process_docs(dataset):
    """The original instruction, context and question, without the numbered option list; the options are the answer choices."""
    def _p(doc):
        q = f"""다음을 읽고 정답으로 알맞은 것을 고르시요.
### Context: {doc["context"]}
### Question: {doc["question"]}
### Answer: 주어진 문제의 정답은"""
        return {"question": q, "choices": [str(doc[f"option#{i}"]).strip() for i in range(1, 6)], "gold": int(doc["gold"]) - 1}
    return dataset.map(_p)

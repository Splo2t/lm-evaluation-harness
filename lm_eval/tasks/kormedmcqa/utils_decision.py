def process_docs(dataset):
    return dataset.map(lambda d: {"choices": [str(d[k]).strip() for k in "ABCDE"]})

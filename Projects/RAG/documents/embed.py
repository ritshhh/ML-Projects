
def embed_chunks(chunks:list, model):
    encodings = model.encode(chunks)
    return encodings
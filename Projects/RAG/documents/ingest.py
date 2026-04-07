import nltk
import logging

def chunk_document(file_content: str, chunk_size = 500, overlap = 50):
    """
    Chunks the file and returns a list of chunks
    """
    sentence_list = nltk.sent_tokenize(file_content)
    chunks = []
    chunk = ""
    for sentence in sentence_list:
        if len(chunk) <= chunk_size:
            chunk = chunk + sentence
        else:
            chunks.append(chunk)
            chunk = chunk[chunk_size - overlap:] + sentence

    chunks.append(chunk)
    return chunks

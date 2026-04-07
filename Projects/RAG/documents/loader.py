
import pypdf
import docx
import os
import logging
from pathlib import Path

def load_documents(folder_path: str) -> list[dict]:
    documents = []

    for fpath,_,files in os.walk(folder_path):
        for file in files:
            extention = os.path.splitext(file)[1]
            if extention == ".pdf":
                pdf_files_content = ""
                reader = pypdf.PdfReader(os.path.join(fpath,file))
                for page in reader.pages:
                    pdf_files_content += page.extract_text()
                documents.append({"text":pdf_files_content,"source":file})
            elif extention == ".docx":
                    doc = docx.Document(os.path.join(fpath, file))
                    text = "\n".join([para.text for para in doc.paragraphs])
                    documents.append({"text": text, "source": file})

    return documents

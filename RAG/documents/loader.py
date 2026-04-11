import pypdf
import docx
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def load_documents(folder_path: str) -> list[dict]:
    """Load documents from a specified folder path.
       Supported formats: PDF and DOCX."""
    documents = []
    try:
        for fpath,_,files in os.walk(folder_path):
            for file in files:
                logger.info("loading file: " + file)
                extention = os.path.splitext(file)[1]
                if extention == ".pdf":
                    pdf_files_content = ""
                    try:
                        reader = pypdf.PdfReader(os.path.join(fpath,file))
                    except Exception as e:
                        logger.error(f"Error reading PDF file {file}: {e}")
                        continue                
                    for page in reader.pages:
                        pdf_files_content += page.extract_text()
                    if not pdf_files_content.strip():
                        logger.warning(f"Empty content extracted from {file} — skipping")
                        continue    
                    documents.append({"text":pdf_files_content,"source":file})
                elif extention == ".docx":
                    try:
                        doc = docx.Document(os.path.join(fpath, file))
                        text = "\n".join([para.text for para in doc.paragraphs])
                        documents.append({"text": text, "source": file})
                    except Exception as e:
                        logger.error(f"Error reading DOCX file {file}: {e}")
                        continue

        return documents
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        return []
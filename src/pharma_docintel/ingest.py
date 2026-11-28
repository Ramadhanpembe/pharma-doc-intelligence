import io
import os
import uuid

import pymupdf
from PIL import Image

from .classify import classify_document_type
from .config import DEFAULT_MODEL, OCR_DPI
from .schema import LogicalDoc, PageInfo


def printer(content, symbol=""):
    print(symbol * 100)
    print(content)
    print(symbol * 100)


def ocr_page(page):
    import pytesseract

    pix = page.get_pixmap(dpi=OCR_DPI)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img)


def read_pdf(filename):
    pages = []
    doc = pymupdf.open(filename)
    for idx, page in enumerate(doc):
        text = page.get_text()
        if not text.strip():
            print(f"The page {idx + 1} is likely scanned!")

            try:
                text = ocr_page(page)
                print(f"    Page {idx + 1}: OCR extracted {len(text)} chars")
            except Exception as e:
                print(f"    Page {idx + 1}: OCR failed - {e}")
                text = ""
        pages.append({"id": idx, "text": text})
    doc.close()
    return pages


def get_logical_docs(pages_info):
    """Group the classified pages into logical documents.

    A page with page_in_doc == 0 opens a new document, the pages after it are
    appended until the next one opens.
    """
    logical_docs = []
    current_doc = None

    for page_info in pages_info:
        if page_info.page_in_doc == 0 or current_doc is None:
            current_doc = LogicalDoc(
                doc_id=page_info.doc_id,
                doc_type=page_info.doc_type,
                page_start=page_info.page_num,
                source_file=page_info.source_file,
            )
            logical_docs.append(current_doc)

        current_doc.text += "\n\n" + page_info.text
        current_doc.page_end = page_info.page_num

    printer(f"{len(logical_docs)} logical docs are created!", symbol="-")
    return logical_docs


def get_docs(files, model=DEFAULT_MODEL):
    if not files:
        raise ValueError("No files to process")

    pages_info = []
    for filename in files:
        pages = read_pdf(filename)
        # page numbers keep counting across files, so citations stay unique per batch
        pages_info += [
            PageInfo(
                page_num=len(pages_info) + i + 1,
                text=page["text"],
                source_file=os.path.basename(filename),
            )
            for i, page in enumerate(pages)
        ]

    if not any(page.text.strip() for page in pages_info):
        raise ValueError("No text extracted from PDF")

    print(f"Extracted {len(pages_info)} pages")

    page_in_doc = 0
    doc_id = None
    prev_doc_type = None
    prev_source = None

    for page_info in pages_info:
        doc_type = classify_document_type(page_info.text, model=model)

        # a new file always starts a new document, even if the type repeats
        is_new_doc = doc_type != prev_doc_type or page_info.source_file != prev_source

        if is_new_doc:
            doc_id = str(uuid.uuid4())
            page_in_doc = 0
        else:
            page_in_doc += 1

        prev_doc_type = doc_type
        prev_source = page_info.source_file

        # update page_info
        page_info.doc_id = doc_id
        page_info.doc_type = doc_type
        page_info.page_in_doc = page_in_doc

        printer(f"Page {page_info.page_num} ({page_info.source_file}) -> {doc_type}")

    logical_docs = get_logical_docs(pages_info)

    return pages_info, logical_docs

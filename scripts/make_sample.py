"""Build a fictional supplier bundle to try the pipeline on.

Every company, product and number here is made up, so the repo never ships
real externship data. The last page is saved as an image only, like a scan,
so the OCR fallback gets used too.

Run: uv run python scripts/make_sample.py
"""

import os

import pymupdf as fitz

PAGES = [
    ("Cover Letter", """Northwind BioSupplies Ltd.
12 Harbour Road, Riverton

To Whom It May Concern,

This letter accompanies the documentation package for the FlowSafe 200 Single-Use Tubing Kit
(article number NW-4471). The kit should be stored at 15-25 °C in its original packaging,
away from direct sunlight and moisture. Do not freeze. Shelf life is 36 months from the
date of manufacture when stored as recommended.

Please contact our quality team at quality@northwind.example with any questions.

Sincerely,
Dana Okafor, Quality Assurance Manager"""),
    ("Certificate of Quality", """CERTIFICATE OF QUALITY

Product: FlowSafe 200 Single-Use Tubing Kit
Article number: NW-4471
Lot number: L-2026-0815
Date of manufacture: 2026-03-02
Expiration date: 2029-03-01

Test results
- Gamma irradiation: 25-40 kGy, PASS
- Bioburden: < 10 CFU per unit, PASS
- Endotoxin: < 0.25 EU/mL, PASS
- Visual inspection: no defects, PASS

This lot meets all release specifications."""),
    ("Packaging Specification", """PACKAGING SPECIFICATION PKG-NW-0042

Primary packaging: PETG blister tray sealed with a Tyvek lid film.
Secondary packaging: corrugated cardboard shipper, 10 kits per case.
Labelling: lot number, expiration date and article number printed on every tray and case.

Configuration change history
- Rev B (2025-11): lid film supplier changed; material grade unchanged.
- Rev A (2024-06): initial release."""),
    ("Packaging Specification", """PACKAGING SPECIFICATION PKG-NW-0042 (continued)

Case dimensions: 60 x 40 x 30 cm. Maximum stacking: 6 cases.
Each tray includes a desiccant sachet to protect against moisture during transport.
Packaging materials are free of latex and DEHP."""),
    ("BSE/TSE Declaration", """BSE/TSE DECLARATION

Northwind BioSupplies declares that no materials of animal origin are used in the
manufacture of the FlowSafe 200 Single-Use Tubing Kit (NW-4471). The product is therefore
considered free of risk of transmitting animal spongiform encephalopathy agents (BSE/TSE)."""),
    ("Material Description", """MATERIAL DESCRIPTION

Tubing: platinum-cured silicone. Connectors: polycarbonate. Clamps: polypropylene.
Sterilization compatibility: gamma irradiation up to 50 kGy; not autoclavable after assembly.
Operating temperature: 2-40 °C. Maximum pressure: 2 bar."""),
    ("Supplier Qualification", """SUPPLIER QUALIFICATION SUMMARY

Supplier: Northwind BioSupplies Ltd.
Certifications: ISO 9001:2015, ISO 13485:2016
Last on-site audit: 2026-01-20, no critical findings, two minor findings closed.
Approved products: FlowSafe 200 (NW-4471), FlowSafe 500 (NW-4475)."""),
    ("Chain of Custody", """CHAIN OF CUSTODY

Assembly: cleanroom ISO Class 7, Riverton plant.
Sterilization: gamma irradiation at a contract facility, certificate on file per lot.
Shipment: released by QA, shipped to the distribution centre under temperature monitoring.
Traceability: every kit traceable from lot number to raw-material batches."""),
]


def scanned_copy(page):
    """Render a text page to an image and put it on a new page, so it has no text layer"""
    pix = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
    scan = fitz.open()
    new_page = scan.new_page(width=page.rect.width, height=page.rect.height)
    new_page.insert_image(new_page.rect, stream=pix.tobytes("png"))
    return scan


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "examples")
    os.makedirs(out_dir, exist_ok=True)
    pdf = fitz.open()
    for i, (_, body) in enumerate(PAGES):
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(56, 56, 540, 790), body, fontsize=11)

        if i == len(PAGES) - 1:
            scan = scanned_copy(page)
            pdf.delete_page(-1)
            pdf.insert_pdf(scan)

    path = os.path.normpath(os.path.join(out_dir, "sample_supplier_bundle.pdf"))
    pdf.save(path, garbage=4, deflate=True)
    print(f"Wrote {path} ({len(PAGES)} pages, last one image-only)")


if __name__ == "__main__":
    main()

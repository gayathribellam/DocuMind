import pymupdf as pdf
from documind.documents import extract, samples


def main():
    with pdf.open(stream=samples()["Cedar Library.pdf"], filetype="pdf") as original:
        pix = original[0].get_pixmap(matrix=pdf.Matrix(2, 2))
    with pdf.open() as scan:
        p = scan.new_page(width=480, height=360)
        p.insert_image(p.rect, pixmap=pix)
        blob = scan.tobytes()
    _, pages, _ = extract({"scan.pdf": blob}, ocr=True)
    assert "membership" in pages[0].text.lower(), pages[0].text
    print("Recognized membership policy in rasterized sample.")


if __name__ == "__main__":
    main()

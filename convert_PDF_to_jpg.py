from pdf2image import convert_from_path

pages = convert_from_path(
    "sample2.pdf",
    poppler_path=r"A:\pancard project\Release-26.02.0-0\poppler-26.02.0\Library\bin"
)

pages[0].save("page1.jpg")
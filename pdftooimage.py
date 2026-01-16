from pdfium2img import convert_pdf_to_images

output_files = convert_pdf_to_images(
    pdf_path="75192.pdf",
    output_dir="output",
    fmt="png",
    dpi=100,
    bg="white",
)

print(output_files)
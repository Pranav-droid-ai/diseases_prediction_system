import pdfkit
import os

# Configure pdfkit
WKHTMLTOPDF_PATH = r'C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe'
config = pdfkit.configuration(wkhtmltopdf=WKHTMLTOPDF_PATH)

# Simple HTML content
html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Test Report</title>
</head>
<body>
    <h1>Test Report</h1>
    <p>This is a test of the PDF generation system.</p>
    <p>If you can read this in a PDF, the system is working!</p>
</body>
</html>
"""

# Ensure reports directory exists
if not os.path.exists('reports'):
    os.makedirs('reports')

# Generate PDF
try:
    output_path = 'reports/test_report.pdf'
    pdfkit.from_string(html_content, output_path, configuration=config)
    print(f"PDF generated successfully at: {output_path}")
except Exception as e:
    print(f"Error generating PDF: {str(e)}") 
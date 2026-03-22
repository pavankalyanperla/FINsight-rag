from setuptools import setup, find_packages

setup(
    name="finsight-rag",
    version="1.0.0",
    description="AI-powered Financial Document Intelligence using Endee Vector Database",
    author="FinSight Contributors",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "anthropic>=0.40.0",
        "sentence-transformers>=3.0.0",
        "requests>=2.31.0",
        "pdfplumber>=0.10.0",
        "PyPDF2>=3.0.0",
        "python-docx>=1.1.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "rich>=13.0.0",
        "typer>=0.12.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "finsight=cli:app",
        ],
    },
)

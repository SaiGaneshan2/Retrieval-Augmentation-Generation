# RAG (Retrieval-Augmented Generation) Pipeline

This repository implements a Retrieval-Augmented Generation (RAG) workflow for extracting, chunking, indexing, and querying information from PDF documents using modern LLM and vector database technologies.

## Features
- **PDF Extraction**: Extracts text from PDF files using LlamaParse.
- **Text Chunking**: Splits extracted text into overlapping, context-aware chunks for better retrieval.
- **Vector Database**: Indexes chunks in Pinecone for semantic search and retrieval.
- **LLM Q&A**: Uses Groq LLM to answer insurance-related questions based on top search results from Pinecone.
- **Automated Q&A Logging**: Saves all Q&A results to timestamped text files.

## File Overview
- `main.py`: Orchestrates the full pipeline: PDF extraction, chunking, vector DB indexing, and Q&A loop. Handles query rewriting, Pinecone search, and LLM answer generation.
- `data_extraction.py`: Contains `DataExtractor` class for extracting text from PDFs or URLs using LlamaParse.
- `chunks.py`: Contains `Chunking` class for splitting and refining text into overlapping chunks using SentenceChunker and OverlapRefinery.
- `vectordb.py`: Contains `VectorDB` class for managing Pinecone index creation, upserting chunks, and querying.
- `requirements.txt`: Lists required Python packages.

## Quick Start
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Set up environment variables**:
   - `PINECONE_API_KEY`: Your Pinecone API key
   - `LLAMA_CLOUD_API_KEY`: Your LlamaParse API key
   - (Optional) Add a `.env` file for local development
3. **Run the pipeline**:
   ```bash
   python main.py
   ```
   - Edit the `pdf_path` in `main.py` to point to your PDF file.

## Requirements
- Python 3.8+
- Pinecone account and API key
- LlamaParse API key
- Groq API key (for LLM Q&A)

## How It Works
1. **Extract**: `DataExtractor` loads and parses the PDF.
2. **Chunk**: `Chunking` splits the text into overlapping, context-rich segments.
3. **Index**: `VectorDB` creates a Pinecone index and upserts the chunks.
4. **Query & Answer**: For each question, the pipeline rewrites the query, retrieves top results from Pinecone, and uses Groq LLM to generate a professional answer.
5. **Log**: All Q&A pairs are saved to a timestamped text file.

## Customization
- **Questions**: Edit the `questions` list in `main.py` to change the Q&A set.
- **Chunking**: Adjust chunk size, overlap, and other parameters in `chunks.py`.
- **Indexing**: Change Pinecone index name or settings in `vectordb.py`.

## Example Output
- Q&A results are saved as `qa_groq_answers_<timestamp>.txt`.

## License
This project is for educational and research purposes. Please ensure you comply with the terms of use for all third-party APIs and services.

---

**Note:**
- API keys and sensitive information should not be committed to version control.
- For production use, review error handling and security best practices.

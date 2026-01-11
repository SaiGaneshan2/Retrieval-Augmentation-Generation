# Hard-Gated Multi-Head RAG System

This repository implements a **Secure, Multi-Head Retrieval-Augmented Generation (RAG)** system. It demonstrates architectural isolation where data from different domains (Avionics, Automotive, Off-Highway, Autism) is stored in strictly separated Pinecone namespaces and can only be accessed via a "Hard-Gated" query interface.

## Features
- **Architectural Isolation**: Data is separated into distinct "Heads" (Namespaces). Cross-contamination is impossible.
- **Hard-Gated Querying**: Users must explicitly select a Knowledge Head before querying.
- **PDF Extraction & Chunking**: Automated ingestion pipeline using LlamaParse.
- **Vector Database**: Indexes chunks in Pinecone with strict namespace segregation.
- **LLM Q&A**: Uses Groq LLM (Llama 3.3 70B) to answer questions based strictly on the selected head's context.

## File Overview
- `ingest.py`: **Run this first.** Handles the ingestion of PDFs. It extracts, chunks, and upserts data into specific Pinecone namespaces (`avionics`, `automotive`, `off_highway`, `autism`).
- `main.py`: **Run this second.** The interactive query interface. It asks you to select a head and allows you to chat with that specific document set.
- `vectordb.py`: Manages Pinecone interactions, enforcing namespace isolation.
- `data_extraction.py` & `chunks.py`: Helper classes for processing PDFs.

## Quick Start
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Set up environment variables**:
   Create a `.env` file with:
   - `PINECONE_API_KEY`
   - `LLAMA_CLOUD_API_KEY`
   - `GROQ_API_KEY`

3. **Ingest Data (First Run Only)**:
   Populate the Pinecone index with the 4 Case Study PDFs.
   ```bash
   python ingest.py
   ```

4. **Run the Secure Query System**:
   Start the interactive chat.
   ```bash
   python main.py
   ```
   - Step 1: Select a Head (e.g., "1" for Avionics).
   - Step 2: Ask questions.
   - Step 3: Type `back` to switch heads or `Q` to quit.

## Requirements
- Python 3.8+
- Pinecone API Key
- LlamaParse API Key
- Groq API Key

## How It Works
1. **Selection**: You "lock in" to a specific namespace (e.g., `autism`).
2. **Retrieval**: The system searches *only* within that Pinecone namespace.
3. **Generation**: The LLM answers using *only* the retrieved context. If the answer isn't there, it says so.

## Team members
- Priyanshu Singh


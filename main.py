

from data_extraction import DataExtractor
from chunks import Chunking
from vectordb import VectorDB
import datetime
from groq import Groq


def main():
    import time
    start_time = time.time()
    pdf_path = r"C:\Users\Saiga\Documents\github\bajaj\incomplete RAG\sample3.pdf"
    extractor = DataExtractor()
    documents = extractor.from_pdf(pdf_path)
    print(f"[Time] After PDF extraction: {time.time() - start_time:.2f} seconds")
    full_text = "\n".join([doc.text for doc in documents])

    chunker = Chunking()
    refined_chunks = chunker.from_text(full_text)
    print(f"[Time] After chunking: {time.time() - start_time:.2f} seconds")

    vector_db = VectorDB()
    vector_db.create_index()
    print(f"[Time] After index creation: {time.time() - start_time:.2f} seconds")
    vector_db.upsert_chunks(refined_chunks)
    print(f"[Time] After upserting chunks: {time.time() - start_time:.2f} seconds")

    print(f"Successfully indexed {len(refined_chunks)} chunks to Pinecone")


    questions = [
        "Who are eligible to be insured under this group travel insurance policy?",
        "What is the entry age limit for insured members?",
        "What are the base covers provided under this policy?",
        "Can you explain the details of the Emergency Accidental Hospitalization cover?",
        "What is covered under the Personal Accident section, and what are the compensation limits for death and disability?",
        "How does the policy cover outpatient (OPD) treatment in emergencies?",
        "What optional covers can be added, and what additional benefits do they provide?",
        "How does the policy cover theft or loss of baggage and personal belongings?",
        "What is the coverage for travel delay and missed connections?",
        "What are the necessary documents required to file a claim for hospitalization under emergency accidental coverage?",
        "How soon should a claim be notified to the insurer after an incident?",
        "What are the steps an insured must follow in case of loss or theft of checked baggage?",
        "What is the procedure and documents required for filing a Personal Accident claim?",
        "How long does the insurer typically take to settle claims once all documents are submitted?",
        "What are common reasons for claim rejection under this policy?",
        "What are the key exclusions under the Emergency Accidental Hospitalization cover?",
        "Does the policy cover pre-existing diseases or conditions?",
        "Are there exclusions related to hazardous occupations or activities?",
        "What are the deductible limits, and how do they apply?",
        "What happens in case of policy cancellation during the period?",
        "Are there any automatic extensions of the coverage period, say for delays?",
        "Does the policy cover losses due to terrorism?",
        "What is the policy's stance on fraudulent claims?",
        "How are disputes or claim disagreements resolved according to the policy?",
        "What assistance services are provided under the policy, especially for emergency medical evacuations?",
        "Are adventure sports covered under this policy by default or need a separate endorsement?",
        "What coverage is provided for pets traveling with the insured?",
        "How is hijack distress allowance triggered, and what compensation is provided?",
        "What coverage is available for loss or misuse of debit or credit cards during travel?",
        "my life sucks"
    ]

    instruction = (
        'You are a Retrieval Augmentation Expert professional human, your role is to look at the "Pinecone Search Results for Query", '
        'look at its question and then you are given with top 3 search results of pinecone. '
        'Read the query, read the 3 results, give the most accurate answer from the search results, in professional human English. '
        'If the top 3 results are not relevant to the query, then say it is not relevant to the document provided.\n\n'
    )
    client = Groq(api_key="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")

    # Prepare to write all Q&A to a txt file
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_filename = f"qa_groq_answers_{timestamp}.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        for idx, query_text in enumerate(questions, 1):
            q_start = time.time()
            # --- Step 1: Rewrite the query to include age, location, procedure, policy duration if relevant ---
            rewrite_prompt = (
                "Rewrite the following insurance-related question to explicitly include, if relevant, details such as age, procedure, location, and policy duration. "
                "If these details are not applicable to the question, leave the question unchanged.\n\n"
                f"Original question: {query_text}\nRewritten question:"
            )
            rewrite_completion = client.chat.completions.create(
                model="moonshotai/kimi-k2-instruct",
                messages=[{"role": "user", "content": rewrite_prompt}],
                temperature=0.2,
                max_completion_tokens=256,
                top_p=1,
                stream=False,
                stop=None,
            )
            rewritten_query = rewrite_completion.choices[0].message.content.strip()
            print(f"[Time] After query rewrite for Q{idx}: {time.time() - q_start:.2f} seconds")

            # --- Pinecone Top 5 Results ---
            pinecone_results = vector_db.query(rewritten_query, top_k=5)
            print(f"[Time] After Pinecone query for Q{idx}: {time.time() - q_start:.2f} seconds")

            # Build the entire result as a string first
            result = ""
            result += f"Pinecone Search Results for Query: {rewritten_query}\n"
            result += f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            result += "=" * 80 + "\n\n"

            # --- Pinecone Section ---
            result += "PINECONE SEARCH RESULTS TOP 5\n"
            result += "-" * 40 + "\n"
            if 'result' in pinecone_results and 'hits' in pinecone_results['result']:
                for i, hit in enumerate(pinecone_results['result']['hits']):
                    score = hit.get('_score', 0)
                    chunk_text = hit.get('fields', {}).get('chunk_text', 'No text available')
                    chunk_id = hit.get('fields', {}).get('chunk_id', 'Unknown')
                    result += f"RESULT {i+1}\n"
                    result += f"Score: {score:.4f}\n"
                    result += f"Chunk ID: {chunk_id}\n"
                    result += "-" * 30 + "\n"
                    result += f"FULL TEXT:\n{chunk_text}\n"
                    result += "=" * 40 + "\n\n"
            else:
                result += "No results found or unexpected response format in Pinecone\n"
                result += f"Raw response: {pinecone_results}\n"

            # Step 2: Pass result to Groq LLM with enhanced instruction
            llm_start = time.time()
            enhanced_instruction = (
                'You are a Retrieval Augmentation Expert professional human. For the given "Pinecone Search Results for Query", '
                'read the rewritten query and the top 5 search results. In your answer, try to include details such as age, location, procedure, and policy duration if they are present in the results and relevant to the question. '
                'If these details are not present, answer as best as possible from the available information. '
                'Return a structured response containing: Decision (e.g., approved or rejected), Amount (if applicable), and Justification, including mapping of each decision to the specific clause(s) it was based on. '
                'If the top 5 results are not relevant to the query, then say it is not relevant to the document provided.\n\n'
            )
            completion = client.chat.completions.create(
                model="moonshotai/kimi-k2-instruct",
                messages=[
                    {"role": "user", "content": enhanced_instruction + result}
                ],
                temperature=0.6,
                max_completion_tokens=4096,
                top_p=1,
                stream=True,
                stop=None,
            )
            print(f"[Time] After Groq LLM call for Q{idx}: {time.time() - llm_start:.2f} seconds")

            f.write(f"q{idx}) {query_text}\nrewritten_query) {rewritten_query}\nans) ")
            for chunk in completion:
                f.write(chunk.choices[0].delta.content or "")
            f.write("\n" + "-"*80 + "\n")
    print(f"All Q&A written to {output_filename}")

if __name__ == "__main__":
    main()
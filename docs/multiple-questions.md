# Update to the PDF learning guides

The bundled PDFs predate the multiple-question implementation. The current Python source is authoritative.

Steps 1–6 prepare the documents and vectors once. Steps 9, 10 (function definition) and 13 initialize reusable functions and the LLM chain before the loop. Step 7 accepts questions in a while True loop. Exit commands break the loop and empty input continues to the next iteration. Steps 8, 10 (function call), 11, 12 and 14 run for every valid question. Output headings are TOP-K SIMILAR CHUNKS and FINAL RESULT. The next question is then accepted without regenerating document embeddings.

See the root README for the updated architecture and the Python file for exact code.

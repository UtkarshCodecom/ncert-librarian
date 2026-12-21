# NCERT librarian

A small TF-IDF search tool for the [RAG Under Pressure](https://github.com/opencodeiiita/RAGUnderPressure) passages (OpenCode '26, Task 04). For each question it prints the top K passages with the similarity score, passage ID, document ID and the official source Page IDs.

No third-party packages are needed. Python 3.12.10 was used.

## How it works

1. Each passage is one document. Text is lowercased and split into words, and a short list of very common words (the, is, of ...) is dropped.
2. IDF weight of a word = `ln((1 + N) / (1 + df)) + 1`, where N is the number of passages and df is the number of passages that contain the word. Rare words weigh more.
3. A passage vector holds `(1 + ln tf) * idf` for each of its words, scaled to length 1. A question is turned into a vector with the same vocabulary and weights. Words not in the vocabulary are ignored.
4. Score = cosine similarity, which is a dot product because both vectors have length 1.
5. Passages are sorted by score, highest first. Equal scores are sorted by passage ID. Passages with score 0 are never returned, so a question with no matching word gets `[]`.

## Run

Run from the `RAGUnderPressure` folder, with the passage file from Task 03 or from `scripts/extract_pages.py`.

```sh
# Ask one question
python ../ncert-librarian/retrieve.py --passages generated/task04-passages.jsonl --ask "What is the function of mitochondria?" --k 3

# Many questions from a JSONL file, saved as rankings
python ../ncert-librarian/retrieve.py --passages generated/task04-passages.jsonl --queries generated/task04-questions.jsonl --k 3 --output generated/task04-results.jsonl

# Check the rankings with the official validator
python scripts/validate_retrieval.py --passages generated/task04-passages.jsonl --results generated/task04-results.jsonl
```

Question file format, one line per question:

```json
{"question_id":"t04-q1","question":"What is the function of mitochondria?"}
```

## Tests

```sh
python -m unittest
```

No PDFs, extracted text or generated files are stored here.

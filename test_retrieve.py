import unittest

from retrieve import Index, tokenize

PASSAGES = [
    {"passage_id": "b", "document_id": "d", "text": "Mitochondria make energy in the cell.", "source_page_ids": ["p1"]},
    {"passage_id": "a", "document_id": "d", "text": "Chloroplasts in leaf cells capture light.", "source_page_ids": ["p2"]},
    {"passage_id": "c", "document_id": "d", "text": "Leaf cells and mitochondria.", "source_page_ids": ["p3"]},
]


class RetrieveTest(unittest.TestCase):
    def setUp(self):
        self.index = Index(PASSAGES)

    def ids(self, question, k=3):
        return [p["passage_id"] for _, p in self.index.search(question, k)]

    def test_tokenize_drops_stopwords_and_case(self):
        self.assertEqual(tokenize("What is the Function of Mitochondria?"), ["function", "mitochondria"])

    def test_best_match_first(self):
        self.assertEqual(self.ids("mitochondria energy", 1), ["b"])

    def test_two_matching_words_beat_one(self):
        self.assertEqual(self.ids("leaf cells mitochondria", 1), ["c"])

    def test_unknown_word_returns_empty(self):
        self.assertEqual(self.ids("zzyzx"), [])

    def test_k_limits_results(self):
        self.assertEqual(len(self.ids("cells", 2)), 2)

    def test_scores_are_sorted_and_ties_use_passage_id(self):
        hits = self.index.search("cells", 3)
        scores = [s for s, _ in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        tied = Index([
            {"passage_id": "z", "document_id": "d", "text": "same words", "source_page_ids": ["p"]},
            {"passage_id": "m", "document_id": "d", "text": "same words", "source_page_ids": ["p"]},
        ])
        self.assertEqual([p["passage_id"] for _, p in tied.search("same words")], ["m", "z"])


if __name__ == "__main__":
    unittest.main()

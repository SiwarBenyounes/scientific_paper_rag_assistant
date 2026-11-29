import unittest

from backend.core.citation_validation import validate_citations


class CitationValidationTests(unittest.TestCase):
    def setUp(self):
        self.valid = "[Paper A, Results, Page 2]"

    def test_accepts_exact_retrieved_inline_citation(self):
        result = validate_citations(
            f"The result was 0.95 {self.valid}", [self.valid], [self.valid],
            insufficient_evidence=False,
        )
        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(result["cited_sources"], [self.valid])

    def test_rejects_fabricated_inline_citation(self):
        answer = "The result was 0.95 [Invented Paper, Results, Page 8]"
        result = validate_citations(answer, [], [self.valid], insufficient_evidence=False)
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["cited_sources"], [])

    def test_rejects_fabricated_declared_source(self):
        result = validate_citations(
            f"Claim {self.valid}", ["[Fake, Methods, Page 9]"], [self.valid],
            insufficient_evidence=False,
        )
        self.assertTrue(result["insufficient_evidence"])

    def test_answerable_response_without_citation_abstains(self):
        result = validate_citations(
            "An unsupported answer.", [], [self.valid], insufficient_evidence=False
        )
        self.assertTrue(result["insufficient_evidence"])

    def test_partial_answer_can_keep_valid_citation(self):
        result = validate_citations(
            f"The paper reports 0.95 {self.valid}, but not the sample size.",
            [self.valid], [self.valid], insufficient_evidence=True,
            missing_information="Sample size is not reported.",
        )
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["cited_sources"], [self.valid])


if __name__ == "__main__":
    unittest.main()

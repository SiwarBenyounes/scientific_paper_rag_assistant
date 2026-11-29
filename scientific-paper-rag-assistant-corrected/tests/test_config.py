import unittest

from backend.config import RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP, RAG_INCLUDE_REFERENCES


class SharedRAGConfigTests(unittest.TestCase):
    def test_shared_chunking_configuration(self):
        self.assertEqual(RAG_CHUNK_SIZE, 900)
        self.assertEqual(RAG_CHUNK_OVERLAP, 150)
        self.assertFalse(RAG_INCLUDE_REFERENCES)
        self.assertLess(RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE)


if __name__ == "__main__":
    unittest.main()

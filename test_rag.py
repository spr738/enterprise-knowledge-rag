import unittest
from rag import Retriever, answer
class TestRag(unittest.TestCase):
    def test_retrieval(self):
        r=Retriever([{"id":"a","text":"travel expense policy"},{"id":"b","text":"annual leave policy"}])
        self.assertEqual(r.search("travel expense")[0]["id"],"a")
        self.assertEqual(r.search("unmatched"),[])
    def test_no_evidence(self):
        self.assertIn("No supporting",answer("x",[]))
if __name__=="__main__": unittest.main()

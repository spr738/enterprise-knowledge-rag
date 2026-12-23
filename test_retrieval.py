import unittest
from rag import Retriever
class TestRanking(unittest.TestCase):
    def test_ranking(self):
        r=Retriever([{"id":"a","text":"expense travel approval"},{"id":"b","text":"leave calendar"}])
        hits=r.search("travel approval",1)
        self.assertEqual(hits[0]["id"],"a")
        self.assertGreater(hits[0]["score"],0)
if __name__=="__main__": unittest.main()

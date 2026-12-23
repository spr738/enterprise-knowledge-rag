"""Compare lexical retrieval against labelled queries."""
import json
from pathlib import Path
from rag import Retriever
root=Path(__file__).parent
docs=json.loads((root/"docs.json").read_text())
cases=[("travel expense approval","expenses"),("annual leave request","leave"),("training budget review","training")]
r=Retriever(docs)
for k in (1,3):
    hits=sum(expected in {d["id"] for d in r.search(q,k)} for q,expected in cases)
    print("recall@"+str(k),hits/len(cases))

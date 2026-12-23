"""Optional dense retrieval using sentence-transformers and FAISS."""
import json
from pathlib import Path
class SemanticRetriever:
    def __init__(self,docs,model_name="sentence-transformers/all-MiniLM-L6-v2"):
        import faiss
        from sentence_transformers import SentenceTransformer
        self.docs=docs
        self.model=SentenceTransformer(model_name)
        vectors=self.model.encode([d["text"] for d in docs],normalize_embeddings=True).astype("float32")
        self.index=faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
    def search(self,question,k=3):
        q=self.model.encode([question],normalize_embeddings=True).astype("float32")
        scores,indices=self.index.search(q,min(k,len(self.docs)))
        return [dict(self.docs[int(i)],score=float(s)) for s,i in zip(scores[0],indices[0]) if i>=0]
if __name__=="__main__":
    import sys
    docs=json.loads(Path(__file__).with_name("docs.json").read_text())
    print(json.dumps(SemanticRetriever(docs).search(" ".join(sys.argv[1:]) or "expense limit"),indent=2))

"""Local retrieval with optional OpenAI-compatible answer generation."""
import json, math, os, re, urllib.request
from collections import Counter
from pathlib import Path

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class Retriever:
    def __init__(self, docs):
        self.docs = docs
        self.counts = [Counter(tokens(d["text"])) for d in docs]
        self.idf = {t: math.log((1+len(docs))/(1+sum(t in c for c in self.counts)))+1
                    for t in set().union(*(set(c) for c in self.counts))}
        self.vectors = [self.vector(c) for c in self.counts]

    def vector(self, counts):
        v = {t: n*self.idf.get(t, 0) for t,n in counts.items()}
        norm = math.sqrt(sum(x*x for x in v.values())) or 1
        return {t:x/norm for t,x in v.items()}

    def search(self, query, k=3):
        q = self.vector(Counter(tokens(query)))
        scores = [sum(v*q.get(t,0) for t,v in d.items()) for d in self.vectors]
        return [dict(self.docs[i], score=round(scores[i],4))
                for i in sorted(range(len(scores)),key=lambda i:-scores[i])[:k] if scores[i]>0]

def answer(query, hits, use_llm=False):
    if not hits:
        return "No supporting document found."
    if not use_llm:
        return "Extracted evidence:\n" + "\n".join(f"[{d['id']}] {d['text']}" for d in hits)
    key = os.environ["LLM_API_KEY"]
    endpoint = os.environ.get("LLM_BASE_URL","https://api.openai.com/v1").rstrip("/")
    context = "\n".join(f"[{d['id']}] {d['text']}" for d in hits)
    payload = {"model":os.environ.get("LLM_MODEL","gpt-4o-mini"),"messages":[
        {"role":"system","content":"Answer only from the supplied evidence. Cite document IDs. Say when evidence is insufficient."},
        {"role":"user","content":f"Evidence:\n{context}\nQuestion: {query}"}]}
    req = urllib.request.Request(endpoint+"/chat/completions",data=json.dumps(payload).encode(),
            headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("question",nargs="?",default="What is the expense limit?")
    p.add_argument("--llm",action="store_true")
    a=p.parse_args()
    docs=json.loads(Path(__file__).with_name("docs.json").read_text(encoding="utf-8"))
    print(answer(a.question,Retriever(docs).search(a.question),a.llm))

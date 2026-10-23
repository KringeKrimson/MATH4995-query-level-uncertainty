"""Exact candidate retrieval for the predeclared text-only duplicate graph."""
from collections import Counter, defaultdict
from array import array


class Components:
    def __init__(self, n):
        self.parent=list(range(n)); self.size=[1]*n

    def find(self, i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]; i=self.parent[i]
        return i

    def join(self, i, j):
        a,b=self.find(i),self.find(j)
        if a==b:return
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b]


def features(texts, grams=False):
    vocab={}; bags=[]
    for text in texts:
        strings={text[i:i+5] for i in range(len(text)-4)} if grams else set(text.split())
        bags.append(frozenset(vocab.setdefault(t,len(vocab)) for t in strings))
    return bags


def complete_pairs(bags, p, q):
    """Yield every pair with Jaccard >= p/q, using an exact prefix filter.

    Similarity implies overlap >= ceil(p*|current|/q). A suffix of that
    size minus one cannot hold every shared token, so at least one of the
    current prefix tokens occurs in the earlier FULL-set index. Frequency
    ordering improves speed only; no approximate/LSH retrieval is used.
    Integer arithmetic avoids threshold-boundary floating-point changes.
    """
    freq=Counter(t for bag in bags for t in bag)
    index=defaultdict(dict)
    for i,bag in enumerate(bags):
        n=len(bag)
        if not n:continue
        low=(p*n+q-1)//q; high=q*n//p
        prefix=sorted(bag,key=lambda t:(freq[t],t))[:n-low+1]
        candidates=set()
        for token in prefix:
            for size,postings in index[token].items():
                if low<=size<=high:candidates.update(postings)
        for j in sorted(candidates):
            other=bags[j]; overlap=len(bag&other)
            if (p+q)*overlap>=p*(n+len(other)):
                yield j,i
        for token in bag:
            index[token].setdefault(n,array('I')).append(i)


def duplicate_graph(texts, components=None, progress=None):
    graph=components or Components(len(texts)); counts={}
    for name,p,q,grams in [('word_jaccard',4,5,False),('character_5gram_jaccard',17,20,True)]:
        bags=features(texts,grams=grams); count=0
        for a,b in complete_pairs(bags,p,q):
            # For strings shorter than five characters, only exact matching
            # applies. Input texts have already been collapsed by exact key.
            if min(len(texts[a]),len(texts[b]))<5:continue
            if not grams and 5*min(len(texts[a]),len(texts[b]))<4*max(len(texts[a]),len(texts[b])):
                continue
            graph.join(a,b);count+=1
        counts[name]=count
        if progress:progress(name,count)
    return graph,counts

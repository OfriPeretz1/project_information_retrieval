from flask import Flask, request, jsonify

class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

import os, re, pickle, glob
from collections import Counter
import numpy as np
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]
all_stopwords = english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    return [t.group() for t in RE_WORD.finditer(text.lower())
            if t.group() not in all_stopwords]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_title_index = None
_id2title = None
_anchor_vocab = None
_anchor_chunks = None

def load_title_data():
    global _title_index, _id2title
    if _title_index is None:
        with open(os.path.join(BASE_DIR, 'title_index.pkl'), 'rb') as f:
            _title_index = pickle.load(f)
        with open(os.path.join(BASE_DIR, 'id2title.pkl'), 'rb') as f:
            _id2title = pickle.load(f)
    return _title_index, _id2title

def load_anchor_data():
    global _anchor_vocab, _anchor_chunks
    if _anchor_vocab is None:
        with open(os.path.join(BASE_DIR, 'anchor_vocab.pkl'), 'rb') as f:
            _anchor_vocab = pickle.load(f)
        _anchor_chunks = [np.load(p, mmap_mode='r') for p in
                          sorted(glob.glob(os.path.join(BASE_DIR, 'anchor_chunks', 'chunk_*.npy')))]
    return _anchor_vocab, _anchor_chunks

def anchor_docs_for_token(tid, chunks):
    lo = np.uint64(tid) << np.uint64(32)
    hi = lo + (np.uint64(1) << np.uint64(32))
    found = set()
    for arr in chunks:
        i = np.searchsorted(arr, lo)
        j = np.searchsorted(arr, hi)
        found.update((arr[i:j] & np.uint64(0xFFFFFFFF)).tolist())
    return found

_pagerank = None

def load_pagerank():
    global _pagerank
    if _pagerank is None:
        with open(os.path.join(BASE_DIR, 'pagerank.pkl'), 'rb') as f:
            _pagerank = pickle.load(f)
    return _pagerank

_pageviews = None

def load_pageviews():
    global _pageviews
    if _pageviews is None:
        with open(os.path.join(BASE_DIR, 'pageviews.pkl'), 'rb') as f:
            _pageviews = pickle.load(f)
    return _pageviews

@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    tokens = set(tokenize(query))
    scores = body_scores(query)
    if scores:
        max_body = max(scores.values()) or 1.0
        scores = {d:s/max_body for d,s in scores.items()}
        title_index, id2title = load_title_data()
        for tok in tokens:
            for d in title_index.get(tok,[]):
                if d in scores: scores[d] += 0.2/len(tokens)
        vocab, chunks = load_anchor_data()
        for tok in tokens:
            tid = vocab.get(tok)
            if tid is None: continue
            for d in anchor_docs_for_token(tid, chunks):
                if d in scores: scores[d] += 0.1/len(tokens)
        pagerank = load_pagerank(); pageviews = load_pageviews()
        for d in list(scores.keys()):
            scores[d] += 0.02*math.log10(1+pagerank.get(d,0)*1e6) + 0.02*math.log10(1+pageviews.get(d,0))/6
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:100]
        res = [(doc_id, id2title.get(doc_id,'')) for doc_id,_ in ranked]
    # END SOLUTION
    return jsonify(res)

import math, hashlib, types
N_DOCS = 6348910
BLOCK_SIZE = 1999998
_body_index = None
_doc_lengths = None
_locs_cache = {}

def load_body_data():
    global _body_index, _doc_lengths
    if _body_index is None:
        mod = types.ModuleType('inverted_index_gcp')
        class InvertedIndex: pass
        mod.InvertedIndex = InvertedIndex
        import sys
        sys.modules.setdefault('inverted_index_gcp', mod)
        with open(os.path.join(BASE_DIR,'postings_gcp','index.pkl'),'rb') as f:
            _body_index = pickle.load(f)
        with open(os.path.join(BASE_DIR,'doc_lengths.pkl'),'rb') as f:
            _doc_lengths = pickle.load(f)
    return _body_index, _doc_lengths

def token2bucket_id(token):
    return int(hashlib.blake2b(token.encode(), digest_size=5).hexdigest(), 16) % 124

def _read_bin_range(fname, offset, take):
    path = os.path.join(BASE_DIR,'postings_gcp',fname)
    if os.path.exists(path):
        with open(path,'rb') as f:
            f.seek(offset); return f.read(take)
    import requests, google.auth, google.auth.transport.requests
    creds,_ = google.auth.default()
    creds.refresh(google.auth.transport.requests.Request())
    bucket = os.environ.get('IR_BUCKET','assignment3-323041525')
    name = f'postings_gcp/{fname}'
    r = requests.get(f'https://storage.googleapis.com/storage/v1/b/{bucket}/o/{requests.utils.quote(name,safe="")}?alt=media',
                     headers={'Authorization': f'Bearer {creds.token}','Range': f'bytes={offset}-{offset+take-1}'})
    return r.content

def read_posting(word):
    body_index,_ = load_body_data()
    df = body_index.df.get(word,0)
    if df==0: return []
    bucket = token2bucket_id(word)
    if bucket not in _locs_cache:
        with open(os.path.join(BASE_DIR,'postings_gcp',f'{bucket}_posting_locs.pickle'),'rb') as f:
            _locs_cache[bucket]=pickle.load(f)
    data=b''; remaining=df*6
    for fname, offset in _locs_cache[bucket][word]:
        if remaining<=0: break
        take=min(remaining, BLOCK_SIZE-offset)
        data += _read_bin_range(fname, offset, take)
        remaining -= take
    arr=np.frombuffer(data,dtype=np.uint8).reshape(-1,6)
    doc_ids=(arr[:,0].astype(np.int64)<<24)|(arr[:,1].astype(np.int64)<<16)|(arr[:,2].astype(np.int64)<<8)|arr[:,3].astype(np.int64)
    tfs=(arr[:,4].astype(np.int64)<<8)|arr[:,5].astype(np.int64)
    return list(zip(doc_ids.tolist(), tfs.tolist()))

def body_scores(query, alpha=0.05):
    body_index, doc_lengths = load_body_data()
    tokens=tokenize(query)
    if not tokens: return {}
    qtf=Counter(tokens); scores={}; qnorm=0.0
    for tok,qc in qtf.items():
        df=body_index.df.get(tok,0)
        if df==0: continue
        idf=math.log10(N_DOCS/df); qw=(qc/len(tokens))*idf; qnorm+=qw*qw
        for doc_id,tf in read_posting(tok):
            scores[doc_id]=scores.get(doc_id,0.0)+qw*(1+math.log10(tf))*idf
    qnorm=math.sqrt(qnorm) or 1.0
    return {d:s/(qnorm*(doc_lengths.get(d,500)**alpha)) for d,s in scores.items()}

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    scores = body_scores(query)
    _, id2title = load_title_data()
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:100]
    res = [(doc_id, id2title.get(doc_id,'')) for doc_id,_ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    title_index, id2title = load_title_data()
    counts = Counter()
    for tok in set(tokenize(query)):
        for doc_id in title_index.get(tok, []):
            counts[doc_id] += 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    res = [(doc_id, id2title.get(doc_id, '')) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    vocab, chunks = load_anchor_data()
    _, id2title = load_title_data()
    counts = Counter()
    for tok in set(tokenize(query)):
        tid = vocab.get(tok)
        if tid is None:
            continue
        for doc_id in anchor_docs_for_token(tid, chunks):
            counts[doc_id] += 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    res = [(doc_id, id2title.get(doc_id, '')) for doc_id, _ in ranked]
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    pagerank = load_pagerank()
    res = [pagerank.get(int(doc_id), 0.0) for doc_id in wiki_ids]
    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    pageviews = load_pageviews()
    res = [pageviews.get(int(doc_id), 0) for doc_id in wiki_ids]
    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
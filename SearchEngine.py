import os
import math
import string
from collections import defaultdict, Counter


class MiniSearchEngine:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.documents = {}              # doc_id -> text
        self.term_freq = {}              # doc_id -> Counter(word -> count)
        self.inverted_index = defaultdict(set)
        self.idf = {}
        self.doc_vectors = {}
        self.total_docs = 0

        self.load_documents()
        self.build_index()
        self.compute_idf()
        self.compute_doc_vectors()

    # ---------- Text Cleaning ----------
    def clean_text(self, text):
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        return text.split()

    # ---------- Load Documents ----------
    def load_documents(self):
        for filename in os.listdir(self.folder_path):
            if filename.endswith(".txt"):
                path = os.path.join(self.folder_path, filename)
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    self.documents[filename] = content
        self.total_docs = len(self.documents)

    # ---------- Build Inverted Index ----------
    def build_index(self):
        for doc_id, text in self.documents.items():
            words = self.clean_text(text)
            tf = Counter(words)
            self.term_freq[doc_id] = tf

            for word in tf:
                self.inverted_index[word].add(doc_id)

    # ---------- Compute IDF ----------
    def compute_idf(self):
        for word, docs in self.inverted_index.items():
            self.idf[word] = math.log(self.total_docs / len(docs))

    # ---------- Compute TF-IDF Vector for Documents ----------
    def compute_doc_vectors(self):
        for doc_id, tf in self.term_freq.items():
            vector = {}
            for word, count in tf.items():
                tf_value = count
                idf_value = self.idf.get(word, 0)
                vector[word] = tf_value * idf_value
            self.doc_vectors[doc_id] = vector

    # ---------- Cosine Similarity ----------
    def cosine_similarity(self, vec1, vec2):
        dot_product = 0
        for word in vec1:
            if word in vec2:
                dot_product += vec1[word] * vec2[word]

        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))

        if norm1 == 0 or norm2 == 0:
            return 0

        return dot_product / (norm1 * norm2)

    # ---------- Search ----------
    def search(self, query, top_k=3):
        words = self.clean_text(query)
        query_tf = Counter(words)

        query_vector = {}
        for word, count in query_tf.items():
            idf_value = self.idf.get(word, 0)
            query_vector[word] = count * idf_value

        scores = {}

        for doc_id, doc_vector in self.doc_vectors.items():
            similarity = self.cosine_similarity(query_vector, doc_vector)
            if similarity > 0:
                scores[doc_id] = similarity

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return ranked[:top_k]


# ---------- DRIVER ----------
if __name__ == "__main__":
    engine = MiniSearchEngine("documents")

    print("Mini Search Engine (TF-IDF + Cosine Similarity)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Search >> ")
        if query.lower() == "exit":
            break

        results = engine.search(query)

        if not results:
            print("No results found.\n")
        else:
            for doc_id, score in results:
                print(f"\nDocument: {doc_id}")
                print(f"Relevance Score: {round(score, 4)}")
                print("-" * 40)
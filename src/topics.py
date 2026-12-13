"""Тематики документов среза CC: TF-IDF слов -> SVD -> KMeans, имя темы по топ-словам центроида."""
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

K = 15
d = pd.read_parquet("data/sets/share_sample.parquet", columns=["id", "text", "lid"])
d = d[d.lid.isin(["en", "ru"])].reset_index(drop=True)
vec = TfidfVectorizer(max_features=60000, min_df=5, max_df=0.05, sublinear_tf=True,
                      token_pattern=r"(?u)\b[^\W\d_]{4,}\b")
X = vec.fit_transform(d.text.str[:5000])
svd = TruncatedSVD(150, random_state=0)
Z = svd.fit_transform(X)
Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
km = MiniBatchKMeans(K, random_state=0, n_init=5, batch_size=4096).fit(Z)
terms = np.array(vec.get_feature_names_out())
centers = svd.inverse_transform(km.cluster_centers_)
names = {k: "/".join(terms[np.argsort(-centers[k])[:4]]) for k in range(K)}
d["topic"] = [names[k] for k in km.labels_]
d[["id", "topic"]].to_parquet("data/sets/share_topics.parquet", index=False)
print(d.topic.value_counts().to_string())

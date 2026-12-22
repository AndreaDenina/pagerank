# PageRank as a Large Sparse Eigenvalue Problem

## Dataset - https://snap.stanford.edu/data/web-Stanford.html
We used the web-Stanford dataset from Stanford's SNAP Collection. Its nodes are the pages of the standford.edu in 2002 and its directed edges are the hyperlinks between them. Why did we choose this dataset?

***It fits the topic***: PageRank was designed to rank web pages, so the results are easy to interpret.

***It is large and sparse***: it has 281,903 nodes and 2,312,497 edges. Stored densely, G would take about 640 GB, which shows why we apply it implicitly.

***It is still manageable***: about 8 links per node means each matvec should be fast on a laptop.

***It has real structure***: only 53% of the pages are in the largest strongly connected component, so it should be a harder test than our random graph.
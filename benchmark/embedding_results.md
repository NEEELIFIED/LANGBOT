# Embedding models: Gemini vs Harrier

| Dataset | Model | Runs on | Dims | Hit@1 | Recall@5 | nDCG@10 | MRR@10 | Docs/s | Embed all docs | Query ms (median / p95) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact | harrier-0.6b | CPU | 1024 | 0.737 | 0.901 | 0.843 | 0.812 | 0.8 | 43.7 min | 184 / 226 |
| scifact | harrier-270m | CPU | 640 | 0.723 | 0.879 | 0.824 | 0.796 | 3.1 | 10.8 min | 49 / 69 |
| squad | harrier-0.6b | CPU | 1024 | 0.824 | 0.966 | 0.910 | 0.887 | 1.4 | 25.0 min | 164 / 191 |
| squad | harrier-270m | CPU | 640 | 0.800 | 0.946 | 0.893 | 0.866 | 5.6 | 6.1 min | 46 / 57 |
| squad-600 | harrier-0.6b | CPU | 1024 | 0.890 | 0.983 | 0.951 | 0.936 | 1.5 | 6.8 min | 167 / 194 |
| squad-600 | harrier-270m | CPU | 640 | 0.877 | 0.990 | 0.944 | 0.925 | 5.3 | 1.9 min | 47 / 61 |

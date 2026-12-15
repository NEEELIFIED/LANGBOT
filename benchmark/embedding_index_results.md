# IVF+PQ vs exact search on real questions

Same embeddings and right answers as embedding_results.md; only the index changes.
*Same top 5* = share of Flat's top 5 the index also returned. Search time is one question
on one CPU thread, after the question is embedded.

## squad · harrier-270m (2,067 docs, 640 dims, 500 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.800 | 0.946 | 0.893 | 1.00 | 0.226 | 5,168 KB |
| IVF32-PQ20 nprobe=1 | 0.442 | 0.694 | 0.606 | 0.54 | 0.045 | 777 KB |
| IVF32-PQ20 nprobe=4 | 0.492 | 0.792 | 0.685 | 0.59 | 0.050 | 777 KB |
| IVF32-PQ20 nprobe=8 | 0.506 | 0.810 | 0.703 | 0.59 | 0.058 | 777 KB |
| IVF32-PQ40 nprobe=1 | 0.574 | 0.766 | 0.686 | 0.62 | 0.062 | 817 KB |
| IVF32-PQ40 nprobe=4 | 0.654 | 0.876 | 0.784 | 0.68 | 0.067 | 817 KB |
| IVF32-PQ40 nprobe=8 | 0.672 | 0.900 | 0.807 | 0.69 | 0.076 | 817 KB |
| IVF32-PQ80 nprobe=1 | 0.638 | 0.760 | 0.719 | 0.68 | 0.088 | 898 KB |
| IVF32-PQ80 nprobe=4 | 0.720 | 0.882 | 0.825 | 0.76 | 0.103 | 898 KB |
| IVF32-PQ80 nprobe=8 | 0.744 | 0.910 | 0.853 | 0.78 | 0.123 | 898 KB |
| IVF32-PQ40 +re-rank nprobe=4 | 0.758 | 0.892 | 0.842 | 0.94 | 0.079 | 5,985 KB |
| IVF32-PQ40 +re-rank nprobe=8 | 0.782 | 0.922 | 0.870 | 0.97 | 0.087 | 5,985 KB |

## squad · harrier-0.6b (2,067 docs, 1024 dims, 500 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.824 | 0.966 | 0.910 | 1.00 | 0.457 | 8,268 KB |
| IVF32-PQ32 nprobe=1 | 0.542 | 0.764 | 0.674 | 0.56 | 0.067 | 1,233 KB |
| IVF32-PQ32 nprobe=4 | 0.588 | 0.868 | 0.757 | 0.62 | 0.081 | 1,233 KB |
| IVF32-PQ32 nprobe=8 | 0.602 | 0.888 | 0.773 | 0.63 | 0.096 | 1,233 KB |
| IVF32-PQ64 nprobe=1 | 0.622 | 0.776 | 0.720 | 0.63 | 0.092 | 1,298 KB |
| IVF32-PQ64 nprobe=4 | 0.702 | 0.894 | 0.822 | 0.70 | 0.102 | 1,298 KB |
| IVF32-PQ64 nprobe=8 | 0.718 | 0.916 | 0.842 | 0.72 | 0.117 | 1,298 KB |
| IVF32-PQ128 nprobe=1 | 0.660 | 0.788 | 0.739 | 0.69 | 0.140 | 1,427 KB |
| IVF32-PQ128 nprobe=4 | 0.762 | 0.908 | 0.852 | 0.79 | 0.160 | 1,427 KB |
| IVF32-PQ128 nprobe=8 | 0.782 | 0.934 | 0.876 | 0.80 | 0.189 | 1,427 KB |
| IVF32-PQ64 +re-rank nprobe=4 | 0.792 | 0.918 | 0.867 | 0.94 | 0.116 | 9,566 KB |
| IVF32-PQ64 +re-rank nprobe=8 | 0.812 | 0.948 | 0.892 | 0.97 | 0.130 | 9,566 KB |

## squad-600 · harrier-270m (600 docs, 640 dims, 300 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.877 | 0.990 | 0.944 | 1.00 | 0.062 | 1,500 KB |
| IVF16-PQ20 nprobe=1 | 0.623 | 0.827 | 0.745 | 0.65 | 0.042 | 697 KB |
| IVF16-PQ20 nprobe=4 | 0.683 | 0.930 | 0.833 | 0.74 | 0.045 | 697 KB |
| IVF16-PQ20 nprobe=8 | 0.687 | 0.947 | 0.843 | 0.75 | 0.051 | 697 KB |
| IVF16-PQ40 nprobe=1 | 0.693 | 0.843 | 0.779 | 0.67 | 0.056 | 708 KB |
| IVF16-PQ40 nprobe=4 | 0.787 | 0.957 | 0.884 | 0.77 | 0.062 | 708 KB |
| IVF16-PQ40 nprobe=8 | 0.797 | 0.970 | 0.897 | 0.78 | 0.068 | 708 KB |
| IVF16-PQ80 nprobe=1 | 0.727 | 0.837 | 0.794 | 0.72 | 0.084 | 732 KB |
| IVF16-PQ80 nprobe=4 | 0.823 | 0.953 | 0.902 | 0.84 | 0.099 | 732 KB |
| IVF16-PQ80 nprobe=8 | 0.837 | 0.973 | 0.920 | 0.85 | 0.106 | 732 KB |
| IVF16-PQ40 +re-rank nprobe=4 | 0.850 | 0.957 | 0.914 | 0.96 | 0.072 | 2,209 KB |
| IVF16-PQ40 +re-rank nprobe=8 | 0.867 | 0.980 | 0.934 | 0.98 | 0.077 | 2,209 KB |

## squad-600 · harrier-0.6b (600 docs, 1024 dims, 300 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.890 | 0.983 | 0.951 | 1.00 | 0.118 | 2,400 KB |
| IVF16-PQ32 nprobe=1 | 0.620 | 0.787 | 0.719 | 0.65 | 0.063 | 1,112 KB |
| IVF16-PQ32 nprobe=4 | 0.740 | 0.943 | 0.861 | 0.75 | 0.074 | 1,112 KB |
| IVF16-PQ32 nprobe=8 | 0.753 | 0.970 | 0.882 | 0.76 | 0.075 | 1,112 KB |
| IVF16-PQ64 nprobe=1 | 0.687 | 0.790 | 0.750 | 0.69 | 0.089 | 1,130 KB |
| IVF16-PQ64 nprobe=4 | 0.823 | 0.947 | 0.900 | 0.80 | 0.095 | 1,130 KB |
| IVF16-PQ64 nprobe=8 | 0.840 | 0.970 | 0.922 | 0.82 | 0.101 | 1,130 KB |
| IVF16-PQ128 nprobe=1 | 0.713 | 0.793 | 0.763 | 0.71 | 0.165 | 1,168 KB |
| IVF16-PQ128 nprobe=4 | 0.857 | 0.957 | 0.917 | 0.84 | 0.145 | 1,168 KB |
| IVF16-PQ128 nprobe=8 | 0.880 | 0.983 | 0.943 | 0.86 | 0.163 | 1,168 KB |
| IVF16-PQ64 +re-rank nprobe=4 | 0.863 | 0.953 | 0.922 | 0.95 | 0.109 | 3,531 KB |
| IVF16-PQ64 +re-rank nprobe=8 | 0.890 | 0.980 | 0.949 | 0.99 | 0.131 | 3,531 KB |

## scifact · harrier-270m (2,000 docs, 640 dims, 300 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.723 | 0.879 | 0.824 | 1.00 | 0.292 | 5,000 KB |
| IVF32-PQ20 nprobe=1 | 0.433 | 0.558 | 0.506 | 0.42 | 0.044 | 775 KB |
| IVF32-PQ20 nprobe=4 | 0.533 | 0.756 | 0.668 | 0.54 | 0.049 | 775 KB |
| IVF32-PQ20 nprobe=8 | 0.543 | 0.779 | 0.689 | 0.56 | 0.054 | 775 KB |
| IVF32-PQ40 nprobe=1 | 0.460 | 0.564 | 0.523 | 0.45 | 0.058 | 814 KB |
| IVF32-PQ40 nprobe=4 | 0.603 | 0.771 | 0.705 | 0.61 | 0.066 | 814 KB |
| IVF32-PQ40 nprobe=8 | 0.627 | 0.804 | 0.736 | 0.65 | 0.076 | 814 KB |
| IVF32-PQ80 nprobe=1 | 0.497 | 0.570 | 0.542 | 0.49 | 0.088 | 892 KB |
| IVF32-PQ80 nprobe=4 | 0.660 | 0.798 | 0.742 | 0.70 | 0.099 | 892 KB |
| IVF32-PQ80 nprobe=8 | 0.687 | 0.830 | 0.772 | 0.74 | 0.117 | 892 KB |
| IVF32-PQ40 +re-rank nprobe=4 | 0.667 | 0.798 | 0.751 | 0.83 | 0.081 | 5,814 KB |
| IVF32-PQ40 +re-rank nprobe=8 | 0.690 | 0.832 | 0.784 | 0.90 | 0.095 | 5,814 KB |

## scifact · harrier-0.6b (2,000 docs, 1024 dims, 300 questions)

| Method | Hit@1 | Recall@5 | nDCG@10 | Same top 5 | Search ms | Size |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 0.737 | 0.901 | 0.843 | 1.00 | 0.447 | 8,000 KB |
| IVF32-PQ32 nprobe=1 | 0.477 | 0.575 | 0.538 | 0.45 | 0.071 | 1,231 KB |
| IVF32-PQ32 nprobe=4 | 0.630 | 0.782 | 0.726 | 0.59 | 0.072 | 1,231 KB |
| IVF32-PQ32 nprobe=8 | 0.643 | 0.807 | 0.748 | 0.61 | 0.085 | 1,231 KB |
| IVF32-PQ64 nprobe=1 | 0.500 | 0.594 | 0.557 | 0.48 | 0.097 | 1,293 KB |
| IVF32-PQ64 nprobe=4 | 0.660 | 0.814 | 0.753 | 0.66 | 0.103 | 1,293 KB |
| IVF32-PQ64 nprobe=8 | 0.673 | 0.843 | 0.779 | 0.68 | 0.113 | 1,293 KB |
| IVF32-PQ128 nprobe=1 | 0.523 | 0.589 | 0.565 | 0.50 | 0.135 | 1,418 KB |
| IVF32-PQ128 nprobe=4 | 0.687 | 0.814 | 0.765 | 0.74 | 0.158 | 1,418 KB |
| IVF32-PQ128 nprobe=8 | 0.703 | 0.859 | 0.800 | 0.78 | 0.183 | 1,418 KB |
| IVF32-PQ64 +re-rank nprobe=4 | 0.693 | 0.818 | 0.772 | 0.85 | 0.114 | 9,293 KB |
| IVF32-PQ64 +re-rank nprobe=8 | 0.713 | 0.863 | 0.807 | 0.93 | 0.129 | 9,293 KB |

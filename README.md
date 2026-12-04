
# COE 502 - Parallel PageRank

Serial and parallel PageRank using C++ and OpenMP
Python is used for experiment automation and plotting

!! the submitted results use 300 fixed iterations, three repetitions, and 1, 2, 4, 8 and 16 threads, so incase of rernunning the program back up these files !!

## Build

Requires GCC/G++ with OpenMP and Python 3

Windows:
    g++ -O3 -fopenmp pagerank.cpp -o pagerank.exe

Linux:
    g++ -O3 -fopenmp pagerank.cpp -o pagerank

## Run

Arguments:
    pagerank <dataset> <threads> <schedule> <chunk> <iterations>

Convergence mode:
    ./pagerank.exe datasets/pr_s10k_100k.txt 4 static 0 0

Fixed iterations:
    ./pagerank.exe datasets/pr_s100k_1m.txt 4 dynamic 64 300

Dangling-node test:
    ./pagerank.exe datasets/test_dangling.txt 4 static 0 0

Use ./pagerank instead of ./pagerank.exe on Linux.

An iteration value of 0 enables convergence mode.

## Experiments and Plots

    python -m pip install -r requirements.txt
    python run_experiments.py
    python plot_results.py

## Folders

- datasets/: Input graphs
- results/: Raw and summarized timing data
- plots/: Performance plots
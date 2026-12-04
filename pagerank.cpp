
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <omp.h>

using namespace std;

const double DAMPING = 0.85;
const double TOLERANCE = 1e-8;
const int MAX_ITERATIONS = 100;

// Graph and result structures

struct Graph {
    int N = 0;
    int M = 0;
    int danglingCount = 0;
    vector<vector<int>> incoming;
    vector<int> outdegree;
};

struct Result {
    vector<double> rank;
    int iterations = 0;
    double maxChange = 0.0;
    double rankSum = 0.0;
    double executionTime = 0.0;
};

// Read and construct the graph

bool readGraph(const string& filename, Graph& graph) {
    ifstream file(filename);

    if (!file.is_open()) {
        cerr << "Error: Cannot open file." << endl;
        return false;
    }

    string line;

    while (getline(file, line)) {
        if (line.empty() || line[0] == '#')
            continue;

        stringstream ss(line);

        if (!(ss >> graph.N >> graph.M)) {
            cerr << "Invalid graph header." << endl;
            return false;
        }

        break;
    }

    if (graph.N <= 0 || graph.M < 0) {
        cerr << "Invalid graph header." << endl;
        return false;
    }

    graph.incoming.resize(graph.N);
    graph.outdegree.assign(graph.N, 0);

    int source, destination;
    int edgeCount = 0;

    // Construct incoming adjacency lists and outdegrees.
    while (getline(file, line)) {
        if (line.empty() || line[0] == '#')
            continue;

        stringstream ss(line);

        if (!(ss >> source >> destination)) {
            cerr << "Invalid edge." << endl;
            return false;
        }

        if (source < 0 || source >= graph.N ||
            destination < 0 || destination >= graph.N) {
            cerr << "Invalid node ID." << endl;
            return false;
        }

        graph.incoming[destination].push_back(source);
        graph.outdegree[source]++;
        edgeCount++;
    }

    file.close();

    if (edgeCount != graph.M) {
        cerr << "Edge count mismatch." << endl;
        return false;
    }

    for (int u = 0; u < graph.N; u++) {
        if (graph.outdegree[u] == 0)
            graph.danglingCount++;
    }

    cout << "Dataset: " << filename << endl;
    cout << "Number of nodes: " << graph.N << endl;
    cout << "Expected edges: " << graph.M << endl;
    cout << "Actual edges: " << edgeCount << endl;
    cout << "Dangling nodes: " << graph.danglingCount << endl;
    cout << "Graph constructed successfully." << endl;

    return true;
}

// Serial PageRank

Result serialPageRank(const Graph& graph, int fixedIterations) {
    int N = graph.N;
    int maxIterations = MAX_ITERATIONS;

    if (fixedIterations > 0) {
        maxIterations = fixedIterations;
    }

    Result result;
    result.rank.assign(N, 1.0 / N);
    vector<double> newRank(N, 0.0);

    // Time only the PageRank iterations.
    double startTime = omp_get_wtime();

    for (int t = 0; t < maxIterations; t++) {
        double danglingMass = 0.0;

        for (int u = 0; u < N; u++) {
            if (graph.outdegree[u] == 0) {
                danglingMass += result.rank[u];
            }
        }

        result.maxChange = 0.0;

        for (int v = 0; v < N; v++) {
            double sum = 0.0;

            for (int u : graph.incoming[v]) {
                sum += result.rank[u] / graph.outdegree[u];
            }

            // Redistribute dangling mass equally.
            newRank[v] = (1.0 - DAMPING) / N
                       + DAMPING * (sum + danglingMass / N);

            result.maxChange = max(
                result.maxChange,
                abs(newRank[v] - result.rank[v])
            );
        }

        // Double buffering
        result.rank.swap(newRank);
        result.iterations++;

        if (fixedIterations == 0 &&
            result.maxChange < TOLERANCE) {
            break;
        }
    }

    result.executionTime = omp_get_wtime() - startTime;

    for (double value : result.rank) {
        result.rankSum += value;
    }

    return result;
}

// Parallel PageRank

Result parallelPageRank(
    const Graph& graph,
    int numThreads,
    const string& scheduleType,
    int chunkSize,
    int fixedIterations
) {
    int N = graph.N;
    int maxIterations = MAX_ITERATIONS;

    if (fixedIterations > 0) {
        maxIterations = fixedIterations;
    }

    Result result;
    result.rank.assign(N, 1.0 / N);
    vector<double> newRank(N, 0.0);

    omp_set_dynamic(0);
    omp_set_num_threads(numThreads);

    if (scheduleType == "static") {
        omp_set_schedule(omp_sched_static, chunkSize);
    } else {
        omp_set_schedule(omp_sched_dynamic, chunkSize);
    }

    double startTime = omp_get_wtime();

    for (int t = 0; t < maxIterations; t++) {
        double danglingMass = 0.0;

        // Sum reduction using static scheduling.
        #pragma omp parallel for schedule(static) reduction(+:danglingMass)
        for (int u = 0; u < N; u++) {
            if (graph.outdegree[u] == 0) {
                danglingMass += result.rank[u];
            }
        }

        double maxChange = 0.0;

        // Runtime scheduling and maximum reduction
        #pragma omp parallel for schedule(runtime) reduction(max:maxChange)
        for (int v = 0; v < N; v++) {
            double sum = 0.0;

            for (int u : graph.incoming[v]) {
                sum += result.rank[u] / graph.outdegree[u];
            }

            newRank[v] = (1.0 - DAMPING) / N
                       + DAMPING * (sum + danglingMass / N);

            maxChange = max(
                maxChange,
                abs(newRank[v] - result.rank[v])
            );
        }

        result.maxChange = maxChange;
        result.rank.swap(newRank);
        result.iterations++;

        if (fixedIterations == 0 &&
            result.maxChange < TOLERANCE) {
            break;
        }
    }

    result.executionTime = omp_get_wtime() - startTime;

    for (double value : result.rank) {
        result.rankSum += value;
    }

    return result;
}

// Correctness verification

bool validateRanks(const Result& result) {
    if (result.rank.empty()) {
        return false;
    }

    for (double value : result.rank) {
        if (!isfinite(value) || value < 0.0) {
            return false;
        }
    }

    if (!isfinite(result.rankSum) ||
        abs(result.rankSum - 1.0) > TOLERANCE) {
        return false;
    }

    return true;
}

double compareResults(
    const Result& serial,
    const Result& parallel
) {
    double maxDifference = 0.0;

    for (size_t v = 0; v < serial.rank.size(); v++) {
        maxDifference = max(
            maxDifference,
            abs(serial.rank[v] - parallel.rank[v])
        );
    }

    return maxDifference;
}

void printResult(const Result& result) {
    cout << "Iterations: " << result.iterations << endl;
    cout << "Final max change: " << result.maxChange << endl;
    cout << "Rank sum: " << result.rankSum << endl;
    cout << "Execution time: "
         << result.executionTime << " seconds" << endl;
}

// Read an integer and reject extra characters
int parseInteger(const string& text) {
    size_t position;
    int value = stoi(text, &position);
    if (position != text.size())
        throw invalid_argument("Expected an integer");
    return value;
}

int main(int argc, char* argv[]) {
    if (argc != 6) {
        cerr << "Usage: pagerank <dataset> <threads> "
             << "<schedule> <chunk> <iterations>" << endl;
        return 1;
    }

    string filename = argv[1];
    string scheduleType = argv[3];

    int numThreads;
    int chunkSize;
    int fixedIterations;

    try {
        numThreads = parseInteger(argv[2]);
        chunkSize = parseInteger(argv[4]);
        fixedIterations = parseInteger(argv[5]);
    } catch (...) {
        cerr << "Invalid numeric parameters." << endl;
        return 1;
    }

    if (numThreads <= 0 ||
        chunkSize < 0 ||
        fixedIterations < 0 ||
        (scheduleType != "static" &&
         scheduleType != "dynamic") ||
        (scheduleType == "dynamic" && chunkSize == 0)) {
        cerr << "Invalid parameters" << endl;
        return 1;
    }

    cout << setprecision(12);

    Graph graph;

    if (!readGraph(filename, graph)) {
        return 1;
    }

    Result serial = serialPageRank(graph, fixedIterations);

    cout << "\n--- Serial PageRank Results ---" << endl;
    printResult(serial);

    Result parallel = parallelPageRank(
        graph,
        numThreads,
        scheduleType,
        chunkSize,
        fixedIterations
    );

    cout << "\n--- Parallel PageRank Results ---" << endl;
    cout << "Requested threads: " << numThreads << endl;
    cout << "Scheduling: " << scheduleType << endl;
    cout << "Chunk size: " << chunkSize << endl;
    cout << "Fixed iterations: " << fixedIterations << endl;

    printResult(parallel);

    bool serialValid = validateRanks(serial);
    bool parallelValid = validateRanks(parallel);

    double maxDifference = compareResults(serial, parallel);

    bool iterationsMatch =
        serial.iterations == parallel.iterations;

    bool stoppingConditionMet;
    if (fixedIterations > 0) {
        stoppingConditionMet = iterationsMatch && serial.iterations == fixedIterations;
    } else {
        stoppingConditionMet = serial.maxChange < TOLERANCE &&
                               parallel.maxChange < TOLERANCE;
    }

    bool correctnessPassed =
        serialValid &&
        parallelValid &&
        iterationsMatch &&
        stoppingConditionMet &&
        isfinite(maxDifference) &&
        maxDifference <= TOLERANCE;

    cout << "\n--- Correctness Comparison ---" << endl;
    cout << "Maximum difference: " << maxDifference << endl;

    cout << "Serial rank validation: "
         << (serialValid ? "YES" : "NO") << endl;

    cout << "Parallel rank validation: "
         << (parallelValid ? "YES" : "NO") << endl;

    cout << "Iteration counts match: "
         << (iterationsMatch ? "YES" : "NO") << endl;

    cout << "Stopping condition satisfied: "
         << (stoppingConditionMet ? "YES" : "NO") << endl;

    cout << "Correctness: " << (correctnessPassed ? "YES" : "NO") << endl;
    if (!correctnessPassed)
        return 1;

    // Performance metrics

    cout << "\n--- Performance Metrics ---" << endl;

    if (isfinite(serial.executionTime) &&
        isfinite(parallel.executionTime) &&
        serial.executionTime > 0 &&
        parallel.executionTime > 0) {

        double speedup =
            serial.executionTime / parallel.executionTime;

        double efficiency = speedup / numThreads;

        cout << "Speedup: " << speedup << endl;
        cout << "Efficiency: " << efficiency * 100.0 << "%" << endl;

        // Karp-Flatt effective serial fraction
        if (numThreads > 1) {
            double serialFraction =
                (1.0 / speedup - 1.0 / numThreads)
                / (1.0 - 1.0 / numThreads);

            cout << "Effective serial fraction: "
                 << serialFraction << endl;
        } else {
            cout << "Effective serial fraction: NA" << endl;
        }

    } else {
        cout << "Timing too short" << endl;
    }

    return 0;
}
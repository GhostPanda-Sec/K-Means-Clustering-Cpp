#include "kmeans.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>

using namespace kmeans;

void print_usage() {
    std::cout << "Usage: kmeans_demo [command]\n\n";
    std::cout << "Commands:\n";
    std::cout << "  basic      Basic clustering demo\n";
    std::cout << "  elbow      Elbow method for optimal k\n";
    std::cout << "  silhouette Silhouette analysis\n";
    std::cout << "  highdim    High-dimensional clustering\n";
    std::cout << "  help       Show this help message\n";
}

void demo_basic() {
    std::cout << "========================================\n";
    std::cout << "K-Means++ Clustering Demo\n";
    std::cout << "========================================\n\n";

    std::cout << "Generating synthetic data with 3 clusters...\n";

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.5);

    for (int i = 0; i < 100; ++i) {
        data.push_back({0.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({5.0 + noise(rng), 5.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({10.0 + noise(rng), 0.0 + noise(rng)});
    }

    std::cout << "Total samples: " << data.size() << "\n\n";

    KMeansParams params;
    params.k = 3;
    params.n_init = 10;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::cout << "Clustering with k=" << params.k << "...\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto result = kmeans.fit(data);
    auto end = std::chrono::high_resolution_clock::now();

    if (!result) {
        std::cerr << "Clustering failed: " << result.error().message << "\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Clustering completed in " << duration.count() << " ms\n\n";

    std::cout << "Final Inertia: " << kmeans.inertia() << "\n";
    std::cout << "Centroids:\n";
    const auto& centroids = kmeans.centroids();
    for (size_t i = 0; i < centroids.size(); ++i) {
        std::cout << "  Cluster " << i << ": [";
        for (size_t j = 0; j < centroids[i].size(); ++j) {
            std::cout << std::fixed << std::setprecision(2) << centroids[i][j];
            if (j + 1 < centroids[i].size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }

    const auto& labels = kmeans.labels();
    std::vector<size_t> cluster_sizes(params.k, 0);
    for (size_t label : labels) {
        cluster_sizes[label]++;
    }

    std::cout << "\nCluster sizes:\n";
    for (size_t i = 0; i < params.k; ++i) {
        std::cout << "  Cluster " << i << ": " << cluster_sizes[i] << " samples\n";
    }

    std::cout << "\nTesting predictions...\n";
    std::vector<Point<double>> test_points = {{0.5, 0.5}, {5.5, 5.5}, {10.5, 0.5}};
    auto pred_result = kmeans.predict(test_points);

    if (pred_result) {
        const auto& predictions = pred_result.value();
        for (size_t i = 0; i < test_points.size(); ++i) {
            std::cout << "  Point [" << test_points[i][0] << ", " << test_points[i][1]
                      << "] -> Cluster " << predictions[i] << "\n";
        }
    }
}

void demo_elbow() {
    std::cout << "========================================\n";
    std::cout << "Elbow Method Demo\n";
    std::cout << "========================================\n\n";

    std::cout << "Generating synthetic data with 4 clusters...\n";

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.4);

    for (int cluster = 0; cluster < 4; ++cluster) {
        for (int i = 0; i < 75; ++i) {
            data.push_back({cluster * 5.0 + noise(rng), cluster * 3.0 + noise(rng)});
        }
    }

    std::cout << "Total samples: " << data.size() << "\n\n";

    std::cout << "Running Elbow Method (k=1 to 8)...\n\n";

    auto elbow_result = ElbowMethod<double>::find_optimal_k(data, 1, 8, 42);

    std::cout << "Inertias by k:\n";
    std::cout << "k\tInertia\n";
    std::cout << "--------------------\n";
    for (size_t i = 0; i < elbow_result.inertias.size(); ++i) {
        std::cout << (i + 1) << "\t" << std::fixed << std::setprecision(2)
                  << elbow_result.inertias[i] << "\n";
    }

    std::cout << "\nOptimal k (by elbow method): " << elbow_result.optimal_k << "\n";

    KMeansParams params;
    params.k = elbow_result.optimal_k;
    params.n_init = 10;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);
    auto result = kmeans.fit(data);

    if (result) {
        std::cout << "\nClustering with optimal k=" << params.k << ":\n";
        std::cout << "Final Inertia: " << kmeans.inertia() << "\n";

        const auto& labels = kmeans.labels();
        std::vector<size_t> cluster_sizes(params.k, 0);
        for (size_t label : labels) {
            cluster_sizes[label]++;
        }

        for (size_t i = 0; i < params.k; ++i) {
            std::cout << "  Cluster " << i << ": " << cluster_sizes[i] << " samples\n";
        }
    }
}

void demo_silhouette() {
    std::cout << "========================================\n";
    std::cout << "Silhouette Analysis Demo\n";
    std::cout << "========================================\n\n";

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int i = 0; i < 100; ++i) {
        data.push_back({0.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({10.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({5.0 + noise(rng), 8.0 + noise(rng)});
    }

    std::cout << "Total samples: " << data.size() << "\n\n";

    std::cout << "Computing silhouette scores for different k values...\n\n";

    std::cout << "k\tSilhouette Score\n";
    std::cout << "------------------------\n";

    for (size_t k = 2; k <= 5; ++k) {
        KMeansParams params;
        params.k = k;
        params.n_init = 5;
        params.random_seed = 42;

        KMeansPlusPlus<double> kmeans(params);
        auto result = kmeans.fit(data);

        if (result) {
            double score = SilhouetteScore<double>::compute(data, kmeans.labels(), k);
            std::cout << k << "\t" << std::fixed << std::setprecision(4) << score << "\n";
        }
    }

    std::cout << "\n(Higher silhouette score indicates better clustering)\n";
}

void demo_highdim() {
    std::cout << "========================================\n";
    std::cout << "High-Dimensional Clustering Demo\n";
    std::cout << "========================================\n\n";

    const size_t dimensions = 20;
    const size_t n_clusters = 4;

    std::cout << "Generating " << dimensions << "-dimensional data with "
              << n_clusters << " clusters...\n";

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.5);

    for (size_t cluster = 0; cluster < n_clusters; ++cluster) {
        for (int i = 0; i < 50; ++i) {
            Point<double> point(dimensions);
            for (size_t j = 0; j < dimensions; ++j) {
                point[j] = cluster * 10.0 + noise(rng);
            }
            data.push_back(point);
        }
    }

    std::cout << "Total samples: " << data.size() << "\n";
    std::cout << "Dimensions: " << dimensions << "\n\n";

    KMeansParams params;
    params.k = n_clusters;
    params.n_init = 5;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    auto start = std::chrono::high_resolution_clock::now();
    auto result = kmeans.fit(data);
    auto end = std::chrono::high_resolution_clock::now();

    if (!result) {
        std::cerr << "Clustering failed\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Clustering completed in " << duration.count() << " ms\n";
    std::cout << "Final Inertia: " << kmeans.inertia() << "\n\n";

    const auto& labels = kmeans.labels();
    std::vector<size_t> cluster_sizes(n_clusters, 0);
    for (size_t label : labels) {
        cluster_sizes[label]++;
    }

    std::cout << "Cluster sizes:\n";
    for (size_t i = 0; i < n_clusters; ++i) {
        std::cout << "  Cluster " << i << ": " << cluster_sizes[i] << " samples\n";
    }

    double silhouette = SilhouetteScore<double>::compute(data, labels, n_clusters);
    std::cout << "\nSilhouette Score: " << std::fixed << std::setprecision(4) << silhouette << "\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage();
        std::cout << "\nRunning default demo (basic)...\n\n";
        demo_basic();
        return 0;
    }

    std::string command = argv[1];

    if (command == "basic") {
        demo_basic();
    } else if (command == "elbow") {
        demo_elbow();
    } else if (command == "silhouette") {
        demo_silhouette();
    } else if (command == "highdim") {
        demo_highdim();
    } else if (command == "help" || command == "--help" || command == "-h") {
        print_usage();
    } else {
        std::cerr << "Unknown command: " << command << "\n";
        print_usage();
        return 1;
    }

    return 0;
}

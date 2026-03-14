#include "kmeans.hpp"
#include <cmath>
#include <iostream>
#include <random>

using namespace kmeans;

class TestRunner {
public:
    int total_tests = 0;
    int passed_tests = 0;
    int failed_tests = 0;

    void run_test(const std::string& test_name, std::function<bool()> test_func) {
        total_tests++;
        std::cout << "Running: " << test_name << " ... ";
        try {
            if (test_func()) {
                passed_tests++;
                std::cout << "PASSED" << std::endl;
            } else {
                failed_tests++;
                std::cout << "FAILED" << std::endl;
            }
        } catch (const std::exception& e) {
            failed_tests++;
            std::cout << "EXCEPTION: " << e.what() << std::endl;
        }
    }

    void print_summary() const {
        std::cout << "\n========================================" << std::endl;
        std::cout << "Test Summary:" << std::endl;
        std::cout << "  Total:  " << total_tests << std::endl;
        std::cout << "  Passed: " << passed_tests << std::endl;
        std::cout << "  Failed: " << failed_tests << std::endl;
        std::cout << "========================================" << std::endl;
    }

    [[nodiscard]] bool all_passed() const { return failed_tests == 0; }
};

bool test_parameter_validation() {
    KMeansParams params;

    params.k = 0;
    auto result = params.validate(10);
    if (result) return false;

    params.k = 5;
    params.max_iterations = 0;
    result = params.validate(10);
    if (result) return false;

    params.max_iterations = 100;
    params.tolerance = -1.0;
    result = params.validate(10);
    if (result) return false;

    params.tolerance = 1e-4;
    params.n_init = 0;
    result = params.validate(10);
    if (result) return false;

    params.n_init = 10;
    params.k = 15;
    result = params.validate(10);
    if (result) return false;

    params.k = 3;
    result = params.validate(10);
    return result.has_value();
}

bool test_empty_dataset() {
    KMeansPlusPlus<double> kmeans;
    std::vector<Point<double>> data;

    auto result = kmeans.fit(data);
    return !result;
}

bool test_dimension_mismatch() {
    KMeansPlusPlus<double> kmeans;
    std::vector<Point<double>> data = {{1.0, 2.0}, {3.0, 4.0, 5.0}};

    auto result = kmeans.fit(data);
    return !result;
}

bool test_simple_clustering() {
    KMeansParams params;
    params.k = 3;
    params.n_init = 5;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int i = 0; i < 50; ++i) {
        data.push_back({0.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 50; ++i) {
        data.push_back({5.0 + noise(rng), 5.0 + noise(rng)});
    }
    for (int i = 0; i < 50; ++i) {
        data.push_back({10.0 + noise(rng), 0.0 + noise(rng)});
    }

    auto result = kmeans.fit(data);
    if (!result) return false;

    auto labels = kmeans.labels();
    if (labels.size() != data.size()) return false;

    const auto& centroids = kmeans.centroids();
    if (centroids.size() != 3) return false;

    return kmeans.inertia() > 0;
}

bool test_prediction() {
    KMeansParams params;
    params.k = 2;
    params.n_init = 5;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0},
                                        {10.0, 10.0}, {10.0, 11.0}, {11.0, 10.0}};

    auto result = kmeans.fit(data);
    if (!result) return false;

    std::vector<Point<double>> test_data = {{0.5, 0.5}, {10.5, 10.5}};
    auto pred_result = kmeans.predict(test_data);
    if (!pred_result) return false;

    const auto& predictions = pred_result.value();
    return predictions.size() == 2;
}

bool test_transform() {
    KMeansParams params;
    params.k = 2;
    params.n_init = 3;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data = {{0.0, 0.0}, {0.0, 1.0}, {10.0, 10.0}, {10.0, 11.0}};

    auto result = kmeans.fit(data);
    if (!result) return false;

    std::vector<Point<double>> test_data = {{5.0, 5.0}};
    auto transform_result = kmeans.transform(test_data);
    if (!transform_result) return false;

    const auto& transformed = transform_result.value();
    return transformed.size() == 1 && transformed[0].size() == 2;
}

bool test_elbow_method() {
    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int i = 0; i < 100; ++i) {
        data.push_back({0.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({5.0 + noise(rng), 5.0 + noise(rng)});
    }
    for (int i = 0; i < 100; ++i) {
        data.push_back({10.0 + noise(rng), 0.0 + noise(rng)});
    }

    auto elbow_result = ElbowMethod<double>::find_optimal_k(data, 1, 5, 42);

    return elbow_result.optimal_k >= 1 && elbow_result.optimal_k <= 5 &&
           elbow_result.inertias.size() == 5;
}

bool test_silhouette_score() {
    KMeansParams params;
    params.k = 2;
    params.n_init = 3;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.2);

    for (int i = 0; i < 50; ++i) {
        data.push_back({0.0 + noise(rng), 0.0 + noise(rng)});
    }
    for (int i = 0; i < 50; ++i) {
        data.push_back({10.0 + noise(rng), 10.0 + noise(rng)});
    }

    auto result = kmeans.fit(data);
    if (!result) return false;

    double score = SilhouetteScore<double>::compute(data, kmeans.labels(), 2);

    return score > 0.0 && score <= 1.0;
}

bool test_prediction_without_training() {
    KMeansPlusPlus<double> kmeans;
    std::vector<Point<double>> data = {{1.0, 2.0}};

    auto result = kmeans.predict(data);
    return !result;
}

bool test_single_cluster() {
    KMeansParams params;
    params.k = 1;
    params.n_init = 3;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.5);

    for (int i = 0; i < 100; ++i) {
        data.push_back({5.0 + noise(rng), 5.0 + noise(rng)});
    }

    auto result = kmeans.fit(data);
    if (!result) return false;

    const auto& centroids = kmeans.centroids();
    if (centroids.size() != 1) return false;

    auto pred_result = kmeans.predict(data);
    if (!pred_result) return false;

    for (size_t label : pred_result.value()) {
        if (label != 0) return false;
    }

    return true;
}

bool test_high_dimensional() {
    KMeansParams params;
    params.k = 3;
    params.n_init = 3;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int cluster = 0; cluster < 3; ++cluster) {
        for (int i = 0; i < 30; ++i) {
            Point<double> point(10);
            for (int j = 0; j < 10; ++j) {
                point[j] = cluster * 10.0 + noise(rng);
            }
            data.push_back(point);
        }
    }

    auto result = kmeans.fit(data);
    if (!result) return false;

    const auto& centroids = kmeans.centroids();
    return centroids.size() == 3 && centroids[0].size() == 10;
}

bool test_convergence() {
    KMeansParams params;
    params.k = 2;
    params.max_iterations = 10;
    params.tolerance = 0.1;
    params.n_init = 1;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data = {{0.0, 0.0}, {0.1, 0.1}, {0.0, 0.1},
                                        {10.0, 10.0}, {10.1, 10.0}, {10.0, 10.1}};

    auto result = kmeans.fit(data);
    return result.has_value();
}

bool test_score_function() {
    KMeansParams params;
    params.k = 2;
    params.n_init = 3;
    params.random_seed = 42;

    KMeansPlusPlus<double> kmeans(params);

    std::vector<Point<double>> data = {{0.0, 0.0}, {0.0, 1.0}, {10.0, 10.0}, {10.0, 11.0}};

    auto result = kmeans.fit(data);
    if (!result) return false;

    auto score_result = kmeans.score(data);
    if (!score_result) return false;

    return score_result.value() < 0;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "K-Means++ Unit Tests" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    TestRunner runner;

    runner.run_test("Parameter Validation", test_parameter_validation);
    runner.run_test("Empty Dataset Handling", test_empty_dataset);
    runner.run_test("Dimension Mismatch Handling", test_dimension_mismatch);
    runner.run_test("Simple Clustering", test_simple_clustering);
    runner.run_test("Prediction", test_prediction);
    runner.run_test("Transform", test_transform);
    runner.run_test("Elbow Method", test_elbow_method);
    runner.run_test("Silhouette Score", test_silhouette_score);
    runner.run_test("Prediction Without Training", test_prediction_without_training);
    runner.run_test("Single Cluster", test_single_cluster);
    runner.run_test("High Dimensional Data", test_high_dimensional);
    runner.run_test("Convergence", test_convergence);
    runner.run_test("Score Function", test_score_function);

    runner.print_summary();

    return runner.all_passed() ? 0 : 1;
}

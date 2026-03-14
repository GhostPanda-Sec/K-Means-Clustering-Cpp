#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <expected>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kmeans {

template<typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

template<Arithmetic T>
using Point = std::vector<T>;

template<Arithmetic T>
using Cluster = std::vector<Point<T>>;

enum class ErrorCode {
    Success,
    InvalidInput,
    DimensionMismatch,
    EmptyDataset,
    InvalidParameter,
    ClusteringFailed,
    InvalidKValue
};

struct KMeansError {
    ErrorCode code;
    std::string message;

    KMeansError(ErrorCode c, std::string_view msg) : code(c), message(msg) {}
};

template<typename T>
using Result = std::expected<T, KMeansError>;

struct KMeansParams {
    size_t k = 3;
    size_t max_iterations = 300;
    double tolerance = 1e-4;
    size_t n_init = 10;
    std::optional<unsigned int> random_seed = std::nullopt;

    [[nodiscard]] Result<bool> validate(size_t n_samples) const {
        if (k == 0) {
            return std::unexpected(KMeansError(ErrorCode::InvalidKValue,
                "k must be greater than 0"));
        }
        if (k > n_samples) {
            return std::unexpected(KMeansError(ErrorCode::InvalidKValue,
                "k cannot be larger than the number of samples"));
        }
        if (max_iterations == 0) {
            return std::unexpected(KMeansError(ErrorCode::InvalidParameter,
                "max_iterations must be greater than 0"));
        }
        if (tolerance < 0) {
            return std::unexpected(KMeansError(ErrorCode::InvalidParameter,
                "tolerance must be non-negative"));
        }
        if (n_init == 0) {
            return std::unexpected(KMeansError(ErrorCode::InvalidParameter,
                "n_init must be greater than 0"));
        }
        return true;
    }
};

template<Arithmetic T = double>
class KMeansPlusPlus {
private:
    KMeansParams params_;
    std::vector<Point<T>> centroids_;
    std::vector<size_t> labels_;
    std::vector<T> inertia_history_;
    mutable std::mt19937 rng_;

    [[nodiscard]] T euclidean_distance(const Point<T>& a, const Point<T>& b) const {
        T sum = T{};
        for (size_t i = 0; i < a.size(); ++i) {
            T diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    [[nodiscard]] T squared_euclidean_distance(const Point<T>& a, const Point<T>& b) const {
        T sum = T{};
        for (size_t i = 0; i < a.size(); ++i) {
            T diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    void initialize_plus_plus(const std::vector<Point<T>>& data) {
        centroids_.clear();
        centroids_.reserve(params_.k);

        std::uniform_int_distribution<size_t> dist(0, data.size() - 1);
        centroids_.push_back(data[dist(rng_)]);

        std::vector<T> distances(data.size());

        for (size_t i = 1; i < params_.k; ++i) {
            T total_distance = T{};

            for (size_t j = 0; j < data.size(); ++j) {
                T min_dist = std::numeric_limits<T>::infinity();
                for (size_t c = 0; c < centroids_.size(); ++c) {
                    T dist = squared_euclidean_distance(data[j], centroids_[c]);
                    if (dist < min_dist) {
                        min_dist = dist;
                    }
                }
                distances[j] = min_dist;
                total_distance += min_dist;
            }

            std::uniform_real_distribution<T> prob_dist(0.0, total_distance);
            T target = prob_dist(rng_);
            T cumulative = T{};
            size_t selected = 0;

            for (size_t j = 0; j < data.size(); ++j) {
                cumulative += distances[j];
                if (cumulative >= target) {
                    selected = j;
                    break;
                }
            }

            centroids_.push_back(data[selected]);
        }
    }

    void initialize_random(const std::vector<Point<T>>& data) {
        centroids_.clear();
        centroids_.reserve(params_.k);

        std::vector<size_t> indices(data.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng_);

        for (size_t i = 0; i < params_.k; ++i) {
            centroids_.push_back(data[indices[i]]);
        }
    }

    [[nodiscard]] size_t assign_cluster(const Point<T>& point) const {
        T min_dist = std::numeric_limits<T>::infinity();
        size_t best_cluster = 0;

        for (size_t i = 0; i < centroids_.size(); ++i) {
            T dist = squared_euclidean_distance(point, centroids_[i]);
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = i;
            }
        }

        return best_cluster;
    }

    [[nodiscard]] bool update_centroids(const std::vector<Point<T>>& data) {
        std::vector<Point<T>> new_centroids(params_.k, Point<T>(data[0].size(), T{}));
        std::vector<size_t> cluster_sizes(params_.k, 0);

        for (size_t i = 0; i < data.size(); ++i) {
            size_t cluster = labels_[i];
            cluster_sizes[cluster]++;
            for (size_t j = 0; j < data[i].size(); ++j) {
                new_centroids[cluster][j] += data[i][j];
            }
        }

        for (size_t i = 0; i < params_.k; ++i) {
            if (cluster_sizes[i] > 0) {
                for (size_t j = 0; j < new_centroids[i].size(); ++j) {
                    new_centroids[i][j] /= static_cast<T>(cluster_sizes[i]);
                }
            } else {
                std::uniform_int_distribution<size_t> dist(0, data.size() - 1);
                new_centroids[i] = data[dist(rng_)];
            }
        }

        T max_shift = T{};
        for (size_t i = 0; i < params_.k; ++i) {
            T shift = euclidean_distance(centroids_[i], new_centroids[i]);
            if (shift > max_shift) {
                max_shift = shift;
            }
        }

        centroids_ = std::move(new_centroids);

        return max_shift > static_cast<T>(params_.tolerance);
    }

    [[nodiscard]] T compute_inertia(const std::vector<Point<T>>& data) const {
        T inertia = T{};
        for (size_t i = 0; i < data.size(); ++i) {
            inertia += squared_euclidean_distance(data[i], centroids_[labels_[i]]);
        }
        return inertia;
    }

    [[nodiscard]] T fit_single(const std::vector<Point<T>>& data) {
        initialize_plus_plus(data);

        labels_.resize(data.size());

        for (size_t iter = 0; iter < params_.max_iterations; ++iter) {
            for (size_t i = 0; i < data.size(); ++i) {
                labels_[i] = assign_cluster(data[i]);
            }

            bool changed = update_centroids(data);

            if (!changed) {
                break;
            }
        }

        return compute_inertia(data);
    }

public:
    explicit KMeansPlusPlus(const KMeansParams& params = KMeansParams{})
        : params_(params) {
        if (params_.random_seed.has_value()) {
            rng_.seed(params_.random_seed.value());
        } else {
            rng_.seed(std::random_device{}());
        }
    }

    [[nodiscard]] Result<bool> fit(const std::vector<Point<T>>& data) {
        if (data.empty()) {
            return std::unexpected(KMeansError(ErrorCode::EmptyDataset,
                "Data cannot be empty"));
        }

        size_t n_samples = data.size();
        if (auto valid = params_.validate(n_samples); !valid) {
            return std::unexpected(valid.error());
        }

        size_t n_features = data[0].size();
        for (const auto& point : data) {
            if (point.size() != n_features) {
                return std::unexpected(KMeansError(ErrorCode::DimensionMismatch,
                    "All points must have the same dimension"));
            }
        }

        T best_inertia = std::numeric_limits<T>::infinity();
        std::vector<Point<T>> best_centroids;
        std::vector<size_t> best_labels;

        for (size_t init = 0; init < params_.n_init; ++init) {
            T inertia = fit_single(data);
            inertia_history_.push_back(inertia);

            if (inertia < best_inertia) {
                best_inertia = inertia;
                best_centroids = centroids_;
                best_labels = labels_;
            }
        }

        centroids_ = std::move(best_centroids);
        labels_ = std::move(best_labels);

        return true;
    }

    [[nodiscard]] Result<std::vector<size_t>> predict(const std::vector<Point<T>>& data) const {
        if (centroids_.empty()) {
            return std::unexpected(KMeansError(ErrorCode::ClusteringFailed,
                "Model has not been fitted yet"));
        }

        std::vector<size_t> predictions;
        predictions.reserve(data.size());

        for (const auto& point : data) {
            predictions.push_back(assign_cluster(point));
        }

        return predictions;
    }

    [[nodiscard]] Result<T> score(const std::vector<Point<T>>& data) const {
        auto pred_result = predict(data);
        if (!pred_result) {
            return std::unexpected(pred_result.error());
        }

        const auto& predictions = pred_result.value();
        T inertia = T{};

        for (size_t i = 0; i < data.size(); ++i) {
            inertia += squared_euclidean_distance(data[i], centroids_[predictions[i]]);
        }

        return -inertia;
    }

    [[nodiscard]] Result<std::vector<Point<T>>> transform(const std::vector<Point<T>>& data) const {
        if (centroids_.empty()) {
            return std::unexpected(KMeansError(ErrorCode::ClusteringFailed,
                "Model has not been fitted yet"));
        }

        std::vector<Point<T>> transformed;
        transformed.reserve(data.size());

        for (const auto& point : data) {
            Point<T> distances;
            distances.reserve(params_.k);
            for (const auto& centroid : centroids_) {
                distances.push_back(euclidean_distance(point, centroid));
            }
            transformed.push_back(std::move(distances));
        }

        return transformed;
    }

    [[nodiscard]] const std::vector<Point<T>>& centroids() const { return centroids_; }
    [[nodiscard]] const std::vector<size_t>& labels() const { return labels_; }
    [[nodiscard]] const std::vector<T>& inertia_history() const { return inertia_history_; }

    [[nodiscard]] T inertia() const {
        if (inertia_history_.empty()) {
            return T{};
        }
        return *std::ranges::min_element(inertia_history_);
    }

    [[nodiscard]] size_t n_iter() const { return params_.max_iterations; }
};

template<Arithmetic T = double>
class ElbowMethod {
public:
    struct ElbowResult {
        size_t optimal_k;
        std::vector<T> inertias;
    };

    [[nodiscard]] static ElbowResult find_optimal_k(const std::vector<Point<T>>& data,
                                                     size_t min_k = 1,
                                                     size_t max_k = 10,
                                                     unsigned int random_seed = 42) {
        std::vector<T> inertias;
        inertias.reserve(max_k - min_k + 1);

        for (size_t k = min_k; k <= max_k; ++k) {
            KMeansParams params;
            params.k = k;
            params.n_init = 5;
            params.random_seed = random_seed;

            KMeansPlusPlus<T> kmeans(params);
            auto result = kmeans.fit(data);

            if (result) {
                inertias.push_back(kmeans.inertia());
            } else {
                inertias.push_back(std::numeric_limits<T>::infinity());
            }
        }

        size_t optimal_k = min_k;
        T max_curvature = T{};

        for (size_t i = 1; i + 1 < inertias.size(); ++i) {
            T curvature = std::abs(inertias[i - 1] - 2 * inertias[i] + inertias[i + 1]);
            if (curvature > max_curvature) {
                max_curvature = curvature;
                optimal_k = min_k + i;
            }
        }

        return {optimal_k, inertias};
    }
};

template<Arithmetic T = double>
class SilhouetteScore {
public:
    [[nodiscard]] static T compute(const std::vector<Point<T>>& data,
                                    const std::vector<size_t>& labels,
                                    size_t k) {
        if (data.size() != labels.size() || data.empty()) {
            return T{};
        }

        T total_score = T{};

        for (size_t i = 0; i < data.size(); ++i) {
            T a = compute_a(data, labels, i);
            T b = compute_b(data, labels, i, k);

            if (a < b) {
                total_score += 1.0 - a / b;
            } else if (a > b) {
                total_score += b / a - 1.0;
            }
        }

        return total_score / static_cast<T>(data.size());
    }

private:
    [[nodiscard]] static T euclidean_distance(const Point<T>& a, const Point<T>& b) {
        T sum = T{};
        for (size_t i = 0; i < a.size(); ++i) {
            T diff = a[i] - b[i];
            sum += diff * diff;
        }
        return std::sqrt(sum);
    }

    [[nodiscard]] static T compute_a(const std::vector<Point<T>>& data,
                                      const std::vector<size_t>& labels,
                                      size_t idx) {
        size_t cluster = labels[idx];
        T sum = T{};
        size_t count = 0;

        for (size_t i = 0; i < data.size(); ++i) {
            if (i != idx && labels[i] == cluster) {
                sum += euclidean_distance(data[idx], data[i]);
                count++;
            }
        }

        return count > 0 ? sum / static_cast<T>(count) : T{};
    }

    [[nodiscard]] static T compute_b(const std::vector<Point<T>>& data,
                                      const std::vector<size_t>& labels,
                                      size_t idx,
                                      size_t k) {
        size_t own_cluster = labels[idx];
        T min_avg_dist = std::numeric_limits<T>::infinity();

        for (size_t cluster = 0; cluster < k; ++cluster) {
            if (cluster == own_cluster) continue;

            T sum = T{};
            size_t count = 0;

            for (size_t i = 0; i < data.size(); ++i) {
                if (labels[i] == cluster) {
                    sum += euclidean_distance(data[idx], data[i]);
                    count++;
                }
            }

            if (count > 0) {
                T avg_dist = sum / static_cast<T>(count);
                if (avg_dist < min_avg_dist) {
                    min_avg_dist = avg_dist;
                }
            }
        }

        return min_avg_dist;
    }
};

}

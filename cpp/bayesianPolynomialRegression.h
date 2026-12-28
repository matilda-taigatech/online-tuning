#pragma once

// C++ port of python/third-draft/bayesianPolynomialRegression.py
//
// Same functions and classes as the Python version. Speed-related differences:
//  * Monomial exponents are computed once (PolyBasis) instead of re-running the
//    get_poly_terms recursion for every evaluation. The order of the terms is
//    identical to get_poly_terms, so coefficient indices mean the same thing.
//  * posteriors() solves the linear system with an LDLT factorisation instead
//    of forming the explicit inverse.
//  * MasterSurrogate::polynomial evaluates the polynomial terms once and dots
//    them with the cached weighted sum of the surrogates' coefficients.
//  * acquisition_function uses NLopt's L-BFGS with an analytic gradient.

#include <Eigen/Dense>

#include <array>
#include <utility>
#include <vector>

using Range = std::pair<double, double>;

// All monomials of `datum` with total degree <= max_deg, in the same order as
// the Python get_poly_terms.
Eigen::VectorXd get_poly_terms(const Eigen::VectorXd& datum, int max_deg);

// The exponents of the monomials returned by get_poly_terms, one row per term
// (num_terms rows, dim columns), in the same order.
std::vector<std::vector<int>> get_poly_exponents(int dim, int max_deg);

// Precomputed monomial basis. Evaluating it costs one small power table and one
// product per term, with no allocations.
// Not thread-safe: it keeps a scratch buffer for the power table.
class PolyBasis {
public:
    PolyBasis() = default;
    PolyBasis(int dim, int max_deg);

    int dim() const { return dim_; }
    int deg() const { return deg_; }
    int size() const { return size_; }

    // out[0..size()) = all monomials of z (z has dim() entries).
    void terms(const double* z, double* out) const;

    // beta . terms(z). If grad is not null, also writes the gradient with
    // respect to the first n_free coordinates of z into grad[0..n_free).
    double value(const double* z, const double* beta, int n_free = 0, double* grad = nullptr) const;

private:
    void fill_powers(const double* z) const;

    int dim_ = 0;
    int deg_ = 0;
    int size_ = 0;
    std::vector<int> exps_;            // size_ x dim_, row major
    mutable std::vector<double> pow_;  // dim_ x (deg_ + 1), pow_[j*(deg_+1)+k] = z_j^k
};

Eigen::MatrixXd get_design_matrix(const Eigen::Ref<const Eigen::MatrixXd>& data, int max_deg);

// Returns (posterior_mu, posterior_lambda).
std::pair<Eigen::VectorXd, Eigen::MatrixXd> posteriors(const Eigen::MatrixXd& design_matrix,
                                                       const Eigen::MatrixXd& prior_lambda,
                                                       const Eigen::VectorXd& prior_mu,
                                                       const Eigen::Ref<const Eigen::VectorXd>& y);

// Returns (mu, lamda).
std::pair<Eigen::VectorXd, Eigen::MatrixXd> blr(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
                                                Eigen::MatrixXd lamda, Eigen::VectorXd mu, int max_deg,
                                                int batch_size = 0);

class SurrogateModel {
public:
    SurrogateModel(const Eigen::VectorXd& beta_mu, const Eigen::MatrixXd& beta_lamda, int dim, int context_dim,
                   int deg);

    void update_posterior(const Eigen::MatrixXd& x, const Eigen::VectorXd& y);
    void set_context(const Eigen::VectorXd& context);
    std::vector<Range> constraints() const;

    // x holds the dim - context_dim free parameters; the context is appended.
    double polynomial(const Eigen::VectorXd& x) const;
    // Same, on a raw array. If grad is not null it gets d/dx (dim - context_dim entries).
    double polynomial(const double* x, double* grad = nullptr) const;

    Eigen::VectorXd beta_mu;
    Eigen::MatrixXd beta_lamda;
    int dim;
    int context_dim;
    int deg;
    int num_param;
    Eigen::VectorXd context;

private:
    PolyBasis basis_;
    mutable Eigen::VectorXd z_;  // scratch: [x, context]
};

class MasterSurrogate {
public:
    MasterSurrogate(int dim, int context_dim, int deg);

    void set_surrogates(const std::vector<SurrogateModel>& surrogates);
    void set_weights(const std::vector<double>& weights);
    void add_surrogate(const Eigen::VectorXd& beta_mu, const Eigen::MatrixXd& beta_lamda, double weight);
    void update_posteriors(const Eigen::MatrixXd& x, const std::vector<Eigen::VectorXd>& y_list);
    void set_context(const Eigen::VectorXd& context_parameters);

    double polynomial(const Eigen::VectorXd& x) const;
    double polynomial(const double* x, double* grad = nullptr) const;

    const std::vector<SurrogateModel>& surrogates() const { return surrogates_; }
    const std::vector<double>& weights() const { return weights_; }

    int dim;
    int context_dim;
    int deg;

private:
    // Rebuilds weighted_beta_ = sum_i weights[i] * surrogates[i].beta_mu.
    // Called by every method that changes surrogates or weights.
    void update_weighted_beta();

    std::vector<SurrogateModel> surrogates_;
    std::vector<double> weights_;

    PolyBasis basis_;
    Eigen::VectorXd context_;
    Eigen::VectorXd weighted_beta_;
    mutable Eigen::VectorXd z_;  // scratch: [x, context]
};

// Minimises the master surrogate over (kP, kI, kD) within the given ranges for
// the given context, then adds a little Gaussian exploration noise.
std::array<double, 3> acquisition_function(MasterSurrogate& master_surrogate,
                                           const Eigen::VectorXd& context_parameters, Range kP_range,
                                           Range kI_range, Range kD_range);

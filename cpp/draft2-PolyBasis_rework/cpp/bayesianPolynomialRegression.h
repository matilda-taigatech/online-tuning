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

// The exponents of the monomials returned by get_poly_terms, one row per term
// (num_terms rows, dim columns), in the same order.
std::vector<std::vector<int>> get_poly_exponents(int dim, int max_deg);

// Precomputed monomial basis: the exponents of every term, and of every nonzero
// partial derivative of every term, are worked out once in the constructor.
class PolyBasis {
public:
    PolyBasis(int dim, int max_deg);

    // Number of terms, i.e. of polynomial coefficients.
    int size() const { return static_cast<int>(exps_.size()); }

    // All monomials of z.
    Eigen::VectorXd terms(const Eigen::VectorXd& z) const;
    // beta . terms(z)
    double value(const Eigen::VectorXd& z, const Eigen::VectorXd& beta) const;
    // d/dz of value(z, beta).
    Eigen::VectorXd gradient(const Eigen::VectorXd& z, const Eigen::VectorXd& beta) const;

private:
    // d/dz_j of term number `term` is factor * prod_k z_k^exps[k].
    struct DerivativeTerm {
        int term;
        int factor;
        Eigen::VectorXi exps;
    };

    std::vector<Eigen::VectorXi> exps_;                     // one per term, dim entries each
    std::vector<std::vector<DerivativeTerm>> derivatives_;  // one list per variable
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

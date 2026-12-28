#include "bayesianPolynomialRegression.h"

#include "random.h"

#include <nlopt.hpp>

#include <algorithm>
#include <cmath>
#include <cassert>
#include <iostream>
#include <stdexcept>

using Eigen::MatrixXd;
using Eigen::VectorXd;

// ---------------------------------------------------------------------------
// Polynomial terms
// ---------------------------------------------------------------------------

// Same recursion as the Python get_poly_terms: for deg = 0..max_deg, append
// datum[0]^deg * get_poly_terms(datum[1:], max_deg - deg).
static void poly_terms_rec(const double* datum, int n, int max_deg, double scale, std::vector<double>& out) {
    double p = 1.0;  // datum[0]^deg
    if (n == 1) {
        for (int deg = 0; deg <= max_deg; ++deg) {
            out.push_back(scale * p);
            p *= datum[0];
        }
        return;
    }
    for (int deg = 0; deg <= max_deg; ++deg) {
        poly_terms_rec(datum + 1, n - 1, max_deg - deg, scale * p, out);
        p *= datum[0];
    }
}

VectorXd get_poly_terms(const VectorXd& datum, int max_deg) {
    std::vector<double> out;
    poly_terms_rec(datum.data(), static_cast<int>(datum.size()), max_deg, 1.0, out);
    return Eigen::Map<VectorXd>(out.data(), static_cast<Eigen::Index>(out.size()));
}

// Same recursion again, but records exponents instead of values.
static void poly_exponents_rec(int pos, int dim, int max_deg, std::vector<int>& prefix,
                               std::vector<std::vector<int>>& out) {
    for (int deg = 0; deg <= max_deg; ++deg) {
        prefix[pos] = deg;
        if (pos == dim - 1)
            out.push_back(prefix);
        else
            poly_exponents_rec(pos + 1, dim, max_deg - deg, prefix, out);
    }
    prefix[pos] = 0;
}

std::vector<std::vector<int>> get_poly_exponents(int dim, int max_deg) {
    std::vector<std::vector<int>> out;
    std::vector<int> prefix(dim, 0);
    poly_exponents_rec(0, dim, max_deg, prefix, out);
    return out;
}

PolyBasis::PolyBasis(int dim, int max_deg) : dim_(dim), deg_(max_deg) {
    const auto exps = get_poly_exponents(dim, max_deg);
    size_ = static_cast<int>(exps.size());
    exps_.reserve(static_cast<size_t>(size_) * dim_);
    for (const auto& row : exps) exps_.insert(exps_.end(), row.begin(), row.end());
    pow_.assign(static_cast<size_t>(dim_) * (deg_ + 1), 1.0);
}

void PolyBasis::fill_powers(const double* z) const {
    const int stride = deg_ + 1;
    for (int j = 0; j < dim_; ++j) {
        double* p = &pow_[j * stride];
        p[0] = 1.0;
        for (int k = 1; k <= deg_; ++k) p[k] = p[k - 1] * z[j];
    }
}

void PolyBasis::terms(const double* z, double* out) const {
    fill_powers(z);
    const int stride = deg_ + 1;
    for (int t = 0; t < size_; ++t) {
        const int* e = &exps_[t * dim_];
        double term = 1.0;
        for (int j = 0; j < dim_; ++j) term *= pow_[j * stride + e[j]];
        out[t] = term;
    }
}

double PolyBasis::value(const double* z, const double* beta, int n_free, double* grad) const {
    fill_powers(z);
    const int stride = deg_ + 1;
    if (grad) std::fill(grad, grad + n_free, 0.0);

    double val = 0.0;
    for (int t = 0; t < size_; ++t) {
        const int* e = &exps_[t * dim_];
        double term = 1.0;
        for (int j = 0; j < dim_; ++j) term *= pow_[j * stride + e[j]];
        val += beta[t] * term;

        if (grad) {
            // d/dz_j z_j^e_j = e_j * z_j^(e_j - 1); product of the other factors
            // is recomputed rather than divided out, since z_j may be 0.
            for (int j = 0; j < n_free; ++j) {
                if (e[j] == 0) continue;
                double d = e[j] * pow_[j * stride + e[j] - 1];
                for (int k = 0; k < dim_; ++k)
                    if (k != j) d *= pow_[k * stride + e[k]];
                grad[j] += beta[t] * d;
            }
        }
    }
    return val;
}

// ---------------------------------------------------------------------------
// Bayesian linear regression
// ---------------------------------------------------------------------------

MatrixXd get_design_matrix(const Eigen::Ref<const MatrixXd>& data, int max_deg) {
    const PolyBasis basis(static_cast<int>(data.cols()), max_deg);
    // Row-major so each row of X is contiguous for PolyBasis::terms.
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> X(data.rows(), basis.size());
    VectorXd datum(data.cols());

    for (Eigen::Index i = 0; i < data.rows(); ++i) {
        datum = data.row(i).transpose();
        basis.terms(datum.data(), X.row(i).data());
    }
    return X;
}

std::pair<VectorXd, MatrixXd> posteriors(const MatrixXd& design_matrix, const MatrixXd& prior_lambda,
                                         const VectorXd& prior_mu, const Eigen::Ref<const VectorXd>& y) {
    MatrixXd posterior_lambda = design_matrix.transpose() * design_matrix + prior_lambda;
    // posterior_lambda is symmetric positive definite: solve instead of inverting.
    VectorXd posterior_mu =
        posterior_lambda.ldlt().solve(design_matrix.transpose() * y + prior_lambda * prior_mu);
    return {posterior_mu, posterior_lambda};
}

std::pair<VectorXd, MatrixXd> blr(const MatrixXd& x, const VectorXd& y, MatrixXd lamda, VectorXd mu, int max_deg,
                                  int batch_size) {
    const int num_data_points = static_cast<int>(y.size());

    if (batch_size == 0) batch_size = num_data_points;

    for (int i = 0; i < num_data_points / batch_size; ++i) {
        const MatrixXd X = get_design_matrix(x.middleRows(i * batch_size, batch_size), max_deg);
        std::tie(mu, lamda) = posteriors(X, lamda, mu, y.segment(i * batch_size, batch_size));
    }

    return {mu, lamda};
}

// ---------------------------------------------------------------------------
// SurrogateModel
// ---------------------------------------------------------------------------

SurrogateModel::SurrogateModel(const VectorXd& beta_mu, const MatrixXd& beta_lamda, int dim, int context_dim,
                               int deg)
    : beta_mu(beta_mu),
      beta_lamda(beta_lamda),
      dim(dim),
      context_dim(context_dim),
      deg(deg),
      context(VectorXd::Zero(context_dim)),
      basis_(dim, deg),
      z_(dim) {
    num_param = basis_.size();
    if (beta_mu.size() != num_param || beta_lamda.rows() != num_param || beta_lamda.cols() != num_param)
        throw std::invalid_argument("SurrogateModel: prior size does not match number of polynomial terms");
}

void SurrogateModel::update_posterior(const MatrixXd& x, const VectorXd& y) {
    std::tie(beta_mu, beta_lamda) = blr(x, y, beta_lamda, beta_mu, deg);
}

void SurrogateModel::set_context(const VectorXd& context) { this->context = context; }

std::vector<Range> SurrogateModel::constraints() const { return std::vector<Range>(dim, Range{0.0, 1.0}); }

double SurrogateModel::polynomial(const VectorXd& x) const {
    assert(x.size() == dim - context_dim);
    return polynomial(x.data());
}

double SurrogateModel::polynomial(const double* x, double* grad) const {
    const int n_free = dim - context_dim;
    std::copy(x, x + n_free, z_.data());
    z_.tail(context_dim) = context;
    return basis_.value(z_.data(), beta_mu.data(), n_free, grad);
}

// ---------------------------------------------------------------------------
// MasterSurrogate
// ---------------------------------------------------------------------------

MasterSurrogate::MasterSurrogate(int dim, int context_dim, int deg)
    : dim(dim),
      context_dim(context_dim),
      deg(deg),
      basis_(dim, deg),
      context_(VectorXd::Zero(context_dim)),
      weighted_beta_(VectorXd::Zero(basis_.size())),
      z_(dim) {}

void MasterSurrogate::set_surrogates(const std::vector<SurrogateModel>& surrogates) {
    surrogates_ = surrogates;
    update_weighted_beta();
}

void MasterSurrogate::set_weights(const std::vector<double>& weights) {
    weights_ = weights;
    update_weighted_beta();
}

void MasterSurrogate::add_surrogate(const VectorXd& beta_mu, const MatrixXd& beta_lamda, double weight) {
    if (surrogates_.size() != weights_.size())
        std::cerr << "WARNING: Length of surrogate model list does not match length of weight list!\n";

    surrogates_.emplace_back(beta_mu, beta_lamda, dim, context_dim, deg);
    weights_.push_back(weight);
    update_weighted_beta();
}

void MasterSurrogate::update_posteriors(const MatrixXd& x, const std::vector<VectorXd>& y_list) {
    if (surrogates_.size() != weights_.size())
        std::cerr << "WARNING: Length of surrogate list does not match length of weights list\n";
    if (weights_.size() != y_list.size())
        std::cerr << "WARNING: Length of weight list does not match length of y values\n";

    for (size_t i = 0; i < surrogates_.size(); ++i) surrogates_[i].update_posterior(x, y_list[i]);
    update_weighted_beta();
}

void MasterSurrogate::set_context(const VectorXd& context_parameters) {
    for (auto& surrogate : surrogates_) surrogate.set_context(context_parameters);
    context_ = context_parameters;
}

void MasterSurrogate::update_weighted_beta() {
    weighted_beta_.setZero(basis_.size());
    const size_t n = std::min(surrogates_.size(), weights_.size());
    for (size_t i = 0; i < n; ++i) weighted_beta_ += weights_[i] * surrogates_[i].beta_mu;
}

double MasterSurrogate::polynomial(const VectorXd& x) const {
    assert(x.size() == dim - context_dim);
    return polynomial(x.data());
}

// sum_i w_i * (phi(x) . mu_i) == phi(x) . (sum_i w_i * mu_i): one evaluation of
// the polynomial terms instead of one per surrogate.
double MasterSurrogate::polynomial(const double* x, double* grad) const {
    const int n_free = dim - context_dim;
    std::copy(x, x + n_free, z_.data());
    z_.tail(context_dim) = context_;
    return basis_.value(z_.data(), weighted_beta_.data(), n_free, grad);
}

// ---------------------------------------------------------------------------
// Acquisition
// ---------------------------------------------------------------------------

static double acquisition_objective(unsigned /*n*/, const double* x, double* grad, void* data) {
    return static_cast<const MasterSurrogate*>(data)->polynomial(x, grad);
}

std::array<double, 3> acquisition_function(MasterSurrogate& master_surrogate, const VectorXd& context_parameters,
                                           Range kP_range, Range kI_range, Range kD_range) {
    master_surrogate.set_context(context_parameters);

    // scipy.optimize.minimize with bounds -> L-BFGS-B. NLopt's L-BFGS also
    // handles box bounds, and here gets the exact gradient.
    nlopt::opt optimizer(nlopt::LD_LBFGS, 3);
    optimizer.set_lower_bounds({kP_range.first, kI_range.first, kD_range.first});
    optimizer.set_upper_bounds({kP_range.second, kI_range.second, kD_range.second});
    optimizer.set_min_objective(acquisition_objective, &master_surrogate);
    optimizer.set_ftol_rel(2.220446049250313e-09);  // scipy L-BFGS-B default ftol
    optimizer.set_maxeval(15000);                   // scipy L-BFGS-B default maxfun

    std::vector<double> x = {0.5 * (kP_range.first + kP_range.second), 0.5 * (kI_range.first + kI_range.second),
                             0.5 * (kD_range.first + kD_range.second)};
    double min_value = 0.0;
    try {
        optimizer.optimize(x, min_value);
    } catch (const nlopt::roundoff_limited&) {
        // Converged as far as floating point allows; x holds the best point.
    } catch (const std::runtime_error& e) {
        // NLopt's L-BFGS sometimes reports a generic failure when its line search
        // cannot improve an already converged point at a bound. Check scipy's
        // L-BFGS-B convergence criterion (projected gradient <= pgtol = 1e-5) and
        // only warn if the point is really not a constrained minimum.
        const std::array<Range, 3> bounds = {kP_range, kI_range, kD_range};
        double grad[3];
        master_surrogate.polynomial(x.data(), grad);
        double projected_grad = 0.0;
        for (int j = 0; j < 3; ++j) {
            const bool blocked = (x[j] <= bounds[j].first && grad[j] > 0) || (x[j] >= bounds[j].second && grad[j] < 0);
            if (!blocked) projected_grad = std::max(projected_grad, std::abs(grad[j]));
        }
        if (projected_grad > 1e-5)
            std::cerr << "WARNING: acquisition optimisation failed (" << e.what()
                      << "), using best point found (projected gradient " << projected_grad << ")\n";
    }

    double kP = x[0] + rng::normal(0, 0.01);
    double kI = x[1] + rng::normal(0, 0.01);
    double kD = x[2] + rng::normal(0, 0.001);

    return {kP, kI, kD};
}

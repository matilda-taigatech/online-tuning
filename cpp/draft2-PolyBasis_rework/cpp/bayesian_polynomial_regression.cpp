#include "bayesian_polynomial_regression.h"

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

static void poly_exponents_rec(int pos, int dim, int max_deg, std::vector<int>& prefix,
                               std::vector<std::vector<int>>& out) {
    for (int deg = 0; deg <= max_deg; ++deg) {
        prefix[pos] = deg;
        if (pos == dim - 1) {
            out.push_back(prefix);
        } else {
            poly_exponents_rec(pos + 1, dim, max_deg - deg, prefix, out);
        }
    }
    prefix[pos] = 0;
}

std::vector<std::vector<int>> get_poly_exponents(int dim, int max_deg) {
    std::vector<std::vector<int>> out;
    std::vector<int> prefix(dim, 0);
    poly_exponents_rec(0, dim, max_deg, prefix, out);
    return out;
}

static double monomial(const Eigen::VectorXd& z, const Eigen::VectorXi& exps) {
    double product = 1.0;
    for (Eigen::Index k = 0; k < z.size(); ++k) {
        for (int i = 0; i < exps(k); ++i) {
            product *= z(k);
        }
    }     
    return product;
}

PolyBasis::PolyBasis(int dim, int max_deg) : derivatives_(dim) {
    const auto exps = get_poly_exponents(dim, max_deg);
    exps_.reserve(exps.size());

    for (int t = 0; t < static_cast<int>(exps.size()); ++t) {
        const Eigen::VectorXi e = Eigen::Map<const Eigen::VectorXi>(exps[t].data(), dim);
        exps_.push_back(e);

        for (int j = 0; j < dim; ++j) {
            if (e(j) == 0) { // the derivative is zero
                continue;  
            }
            
            Eigen::VectorXi lowered = e;
            lowered(j) -= 1;
            derivatives_[j].push_back({t, e(j), lowered});
        }
    }
}

VectorXd PolyBasis::terms(const VectorXd& z) const {
    assert(z.size() == static_cast<Eigen::Index>(derivatives_.size()));

    VectorXd out(size());
    for (int t = 0; t < size(); ++t) {
        out(t) = monomial(z, exps_[t]);
    }
    
    return out;
}

double PolyBasis::value(const VectorXd& z, const VectorXd& beta) const { 
    return beta.dot(terms(z)); 
}

VectorXd PolyBasis::gradient(const VectorXd& z, const VectorXd& beta) const {
    assert(z.size() == static_cast<Eigen::Index>(derivatives_.size()) && beta.size() == size());

    VectorXd grad = VectorXd::Zero(z.size());
    for (Eigen::Index j = 0; j < z.size(); ++j) {
        for (const auto& d : derivatives_[j]) {
            grad(j) += beta(d.term) * d.factor * monomial(z, d.exps);
        }
    }
        
    return grad;
}

// ---------------------------------------------------------------------------
// Bayesian linear regression
// ---------------------------------------------------------------------------

SurrogateModel::SurrogateModel(const VectorXd& beta_mu, const MatrixXd& beta_lamda, double weight)
    : beta_mu(beta_mu), beta_lamda(beta_lamda), weight(weight) {}

void SurrogateModel::update_posterior(const MatrixXd& design_matrix, const VectorXd& y) {
    const MatrixXd posterior_lamda = design_matrix.transpose() * design_matrix + beta_lamda;
    const VectorXd rhs = design_matrix.transpose() * y + beta_lamda * beta_mu;
    // posterior_lamda is symmetric positive definite: solve instead of inverting.
    beta_mu = posterior_lamda.ldlt().solve(rhs);
    beta_lamda = posterior_lamda;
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
      weighted_beta_(VectorXd::Zero(basis_.size())) {}

void MasterSurrogate::add_surrogate(const VectorXd& beta_mu, const MatrixXd& beta_lamda, double weight) {
    const int num_param = basis_.size();
    if (beta_mu.size() != num_param || beta_lamda.rows() != num_param || beta_lamda.cols() != num_param) {
        throw std::invalid_argument("add_surrogate: prior size does not match number of polynomial terms");
    }

    surrogates_.emplace_back(beta_mu, beta_lamda, weight);
    update_weighted_beta();
}

void MasterSurrogate::update_posteriors(const MatrixXd& x, const std::vector<VectorXd>& y_list) {
    if (surrogates_.size() != y_list.size()) {
        std::cerr << "WARNING: Length of surrogate list does not match length of y values\n";
    }

    MatrixXd design_matrix(x.rows(), basis_.size());
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        design_matrix.row(i) = basis_.terms(x.row(i).transpose()).transpose();
    }

    for (size_t i = 0; i < surrogates_.size(); ++i) {
        surrogates_[i].update_posterior(design_matrix, y_list[i]);
    }
    update_weighted_beta();
}

void MasterSurrogate::set_context(const VectorXd& context_parameters) {
    context_ = context_parameters;
}

void MasterSurrogate::update_weighted_beta() {
    weighted_beta_.setZero(basis_.size());
    for (const auto& surrogate : surrogates_) {
        weighted_beta_ += surrogate.weight * surrogate.beta_mu;
    }
}

// sum_i w_i * (phi(x) . mu_i) == phi(x) . (sum_i w_i * mu_i): one evaluation of
// the polynomial terms instead of one per surrogate.
double MasterSurrogate::polynomial(const double* x, double* grad) const {
    const int n_free = dim - context_dim;
    VectorXd z(dim);
    std::copy(x, x + n_free, z.data());
    z.tail(context_dim) = context_;
    if (grad) {
        Eigen::Map<VectorXd>(grad, n_free) = basis_.gradient(z, weighted_beta_).head(n_free);
    }
    return basis_.value(z, weighted_beta_);
}

// ---------------------------------------------------------------------------
// Acquisition
// ---------------------------------------------------------------------------

static double acquisition_objective(unsigned /*n*/, const double* x, double* grad, void* data) {
    return static_cast<const MasterSurrogate*>(data)->polynomial(x, grad);
}

std::array<double, 3> acquisition_function(MasterSurrogate& master_surrogate, const VectorXd& context_parameters,
                                           Range k_p_range, Range k_i_range, Range k_d_range) {
    master_surrogate.set_context(context_parameters);

    // scipy.optimize.minimize with bounds -> L-BFGS-B. NLopt's L-BFGS also
    // handles box bounds, and here gets the exact gradient.
    nlopt::opt optimizer(nlopt::LD_LBFGS, 3);
    optimizer.set_lower_bounds({k_p_range.first, k_i_range.first, k_d_range.first});
    optimizer.set_upper_bounds({k_p_range.second, k_i_range.second, k_d_range.second});
    optimizer.set_min_objective(acquisition_objective, &master_surrogate);
    //optimizer.set_ftol_rel(2.220446049250313e-09);  // scipy L-BFGS-B default ftol
    optimizer.set_ftol_rel(0.0001);
    optimizer.set_maxeval(1500);                   // scipy L-BFGS-B default maxfun

    std::vector<double> x = {0.5 * (k_p_range.first + k_p_range.second), 0.5 * (k_i_range.first + k_i_range.second),
                             0.5 * (k_d_range.first + k_d_range.second)};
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
        const std::array<Range, 3> bounds = {k_p_range, k_i_range, k_d_range};
        double grad[3];
        master_surrogate.polynomial(x.data(), grad);
        double projected_grad = 0.0;
        for (int j = 0; j < 3; ++j) {
            const bool blocked = (x[j] <= bounds[j].first && grad[j] > 0) || (x[j] >= bounds[j].second && grad[j] < 0);
            if (!blocked) {
                projected_grad = std::max(projected_grad, std::abs(grad[j]));
            }
        }
        if (projected_grad > 1e-5) {
            std::cerr << "WARNING: acquisition optimisation failed (" << e.what()
                      << "), using best point found (projected gradient " << projected_grad << ")\n";
        }
    }

    double k_p = x[0] + rng::normal(0, 0.01);
    double k_i = x[1] + rng::normal(0, 0.01);
    double k_d = x[2] + rng::normal(0, 0.01);

    return {k_p, k_i, k_d};
}

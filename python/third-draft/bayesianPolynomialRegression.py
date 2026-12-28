import numpy as np
import scipy.optimize as opt

def get_poly_terms(datum, max_deg):
    if datum.size==1:
        x = np.array([datum[0]**deg for deg in range(max_deg+1)])
        return x

    poly_terms = np.array([])
    for deg in range(max_deg+1):
        poly_terms = np.append(poly_terms, datum[0]**deg*get_poly_terms(datum[1:], max_deg-deg))

    return poly_terms

def get_design_matrix(data, max_deg):
    num_columns = get_poly_terms(data[0,:], max_deg).size
    X = np.ones((data.shape[0], num_columns))

    for i in range(data.shape[0]):
        X[i,:] = get_poly_terms(data[i,:], max_deg)
    return X

def posteriors(design_matrix, prior_lambda, prior_mu, y):
    posterior_lambda = np.matmul(np.transpose(design_matrix), design_matrix) + prior_lambda
    posterior_mu = np.matmul(np.linalg.inv(posterior_lambda), (np.matmul(np.transpose(design_matrix), y) + np.matmul(prior_lambda, prior_mu)))
    return posterior_mu, posterior_lambda

def blr(x, y, lamda, mu, max_deg, batch_size=0):
    num_data_points = y.size
    
    if batch_size == 0:
        batch_size = num_data_points

    for i in range(num_data_points//batch_size):
        X = get_design_matrix(np.array(x[i*batch_size:(i+1)*batch_size]), max_deg)
        mu, lamda = posteriors(X, lamda, mu, np.array(y[i*batch_size:(i+1)*batch_size]))

    return mu, lamda

class SurrogateModel:
    def __init__(self, beta_mu, beta_lamda, dim, context_dim, deg):
        self.beta_mu = beta_mu.reshape(beta_mu.size, -1)
        self.beta_lamda = beta_lamda
        self.dim = dim
        self.context_dim = context_dim
        self.deg = deg
        self.num_param = get_poly_terms(np.ones(dim), deg).size
        self.context = np.zeros(context_dim)

    def update_posterior(self, x, y):
        self.beta_mu, self.beta_lamda = blr(np.array(x), np.array(y), self.beta_lamda, self.beta_mu, self.deg)

    def set_context(self, context):
        self.context = context

    def constraints(self):
        return self.dim*[(0,1)]

    def polynomial(self, x):
        x = np.append(x, self.context)
        x = np.reshape(x, (-1, self.dim))
        X = get_design_matrix(x, self.deg)
        if np.matmul(X, self.beta_mu).size != 1:
            print("poly: ", X.shape, self.beta_mu.shape, np.matmul(X, self.beta_mu).shape)
        #return np.abs(np.matmul(X, self.beta_mu).item())
        return np.matmul(X, self.beta_mu).item()


class MasterSurrogate:
    def __init__(self, dim, context_dim, deg):
        self.surrogates = []
        self.weights = []

        self.dim = dim
        self.context_dim = context_dim
        self.deg = deg

    def set_surrogates(self, surrogates):
        self.surrogates = surrogates

    def add_surrogate(self, beta_mu, beta_lamda, weight):
        if len(self.surrogates) != len(self.weights):
            print("WARNING: Length of surrogate model list does not match length of weight list!")

        self.surrogates.append(SurrogateModel(beta_mu, beta_lamda, self.dim, self.context_dim, self.deg))
        self.weights.append(weight)

    def update_posteriors(self, x, y_list):
        if len(self.surrogates) != len(self.weights):
            print("WARNING: Length of surrogate list does not match length of weights list")
        if len(self.weights) != len(y_list):
            print("WARNING: Length of weight list does not match length of y values")

        for i in range(len(self.surrogates)):
            self.surrogates[i].update_posterior(x, y_list[i])

    def set_context(self, context_parameters):
        for surrogate in self.surrogates:
            surrogate.set_context(context_parameters)

    def polynomial(self, x):
        out = 0
        for i in range(len(self.surrogates)):
            out += self.weights[i]*self.surrogates[i].polynomial(x)
        return out 
    

def acquisition_function(master_surrogate, context_parameters, kP_range, kI_range, kD_range):
    master_surrogate.set_context(context_parameters)
    posterior_min = opt.minimize(master_surrogate.polynomial, x0=[np.mean(kP_range), np.mean(kI_range), np.mean(kD_range)], bounds=[kP_range, kI_range, kD_range])
    kP, kI, kD = posterior_min.x
    kP = kP + np.random.normal(0, 0.01)
    kI = kI + np.random.normal(0, 0.01)
    kD = kD + np.random.normal(0, 0.001)

    return [kP, kI, kD]

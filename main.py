import numpy as np
from scipy.optimize import minimize

Y = [0.0, 3.222, 4.351, 8.867, 11.99]
X1 = [0.0, 0.5, 1.0, 2.0, 4.0]
X2 = [0.0, 1.5, 2.0, 4.0, 5.0]

b_j = [0.5, 1.5]
fzad = 0.001
lam = 0.001

def error_function(X1, X2, Y, b1, b2):
    return sum(
        ((b1**3 * x1**2 + b2**2 * x2) - y) ** 2 
        for x1, x2, y in zip(X1, X2, Y)
    )

f = error_function(X1, X2, Y, *b_j)
print(f'ferror: {f}')

def gradientmethod(X1, X2, Y, b_j, lam, fzad):
    b1, b2 = b_j
    f = error_function(X1, X2, Y, b1, b2)
    iteration = 0

    while f > fzad:
        iteration += 1

        df_db1 = sum(
            2 * ((b1**3 * x1**2 + b2**2 * x2) - y) * (3 * b1**2 * x1**2)
            for x1, x2, y in zip(X1, X2, Y)
        )
        df_db2 = sum(
            2 * ((b1**3 * x1**2 + b2**2 * x2) - y) * (2 * b2 * x2)
            for x1, x2, y in zip(X1, X2, Y)
        )

        b1 -= lam * df_db1
        b2 -= lam * df_db2

        f = error_function(X1, X2, Y, b1, b2)
        print(f"Iteration {iteration}: b1={b1}, b2={b2}, ferror={f}")

    return [b1, b2, iteration]

b1, b2, iter = gradientmethod(X1, X2, Y, b_j, lam, fzad)
print(f"Best parameters found after {iter} iterations: b1 = {b1}, b2 = {b2}")
best_error = error_function(X1, X2, Y, b1, b2)
print(f"Best error: {best_error}")

def error_function_scipy(params):
    b1, b2 = params
    return sum(
        ((b1**3 * x1**2 + b2**2 * x2) - y) ** 2 
        for x1, x2, y in zip(X1, X2, Y)
    )

res = minimize(error_function_scipy, b_j, method='BFGS')
print(f"\nSciPy optimization result: b1 = {res.x[0]}, b2 = {res.x[1]}, error = {res.fun}")
print(f"Count of iterations: {res.nit}")
print(f"Count of function call: {res.nfev}")

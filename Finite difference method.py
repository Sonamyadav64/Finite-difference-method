import numpy as np
import pandas as pd
import sympy as sp

def finite_d(func, var, point, order=1, h=1e-5, method='central'):
    f = sp.lambdify(var, func, 'numpy')  # Fixed typo: lamdify -> lambdify

    if method == 'forward':
        if order == 1:
            value = (f(point + h) - f(point)) / h
            error = h / 2 * sp.diff(func, var, 2).subs(var, point)
        elif order == 2:
            value = (f(point + 2*h) - 2*f(point + h) + f(point)) / h**2
            error = h * sp.diff(func, var, 3).subs(var, point)
        else:
            raise NotImplementedError("Forward method only implemented for orders 1 and 2.")

    elif method == 'backward':
        if order == 1:
            value = (f(point) - f(point - h)) / h
            error = h / 2 * sp.diff(func, var, 2).subs(var, point)
        elif order == 2:
            value = (f(point) - 2*f(point - h) + f(point - 2*h)) / h**2
            error = h * sp.diff(func, var, 3).subs(var, point)
        else:
            raise NotImplementedError("Backward method only implemented for orders 1 and 2.")

    elif method == 'central':
        if order == 1:
            value = (f(point + h) - f(point - h)) / (2*h)
            error = (h**2 / 6) * sp.diff(func, var, 3).subs(var, point)
        elif order == 2:
            value = (f(point + h) - 2*f(point) + f(point - h)) / h**2
            error = (h**2 / 12) * sp.diff(func, var, 4).subs(var, point)
        else:
            raise NotImplementedError("Central method only implemented for orders 1 and 2.")
    
    else:
        raise ValueError("Unknown method. Use 'forward', 'backward', or 'central'.")
    
    return float(value), float(error)


# Example usage
x = sp.symbols('x')
point = np.pi / 4
func = sp.sin(x)

approx1, error1 = finite_d(func, x, point, order=1, method='central')
approx2, error2 = finite_d(func, x, point, order=2, method='central')

print(f"First derivative approximation: {approx1}, Error estimate: {error1}")
print(f"Second derivative approximation: {approx2}, Error estimate: {error2}")

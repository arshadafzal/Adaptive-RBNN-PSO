function y = rbf(x,c,gamma)
%{
Radial Basis Function (Gaussian)

INPUT:
    x     - Input vector
    c     - Center vector
    gamma - Spread parameter (controls width)

OUTPUT:
    y     - RBF output
%}

% Gaussian Radial Basis Function
    y = exp(- gamma*sum((x - c).^2));
end


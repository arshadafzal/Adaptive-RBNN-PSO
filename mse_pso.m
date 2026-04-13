function mse = mse_pso(X,Y,gamma,neuron_idx,center)
%{
INPUT:
    X          - Input data
    Y          - Target values
    gamma      - RBF parameter
    neuron_idx - Index of current neuron
    center     - Center of current neuron

OUTPUT:
    mse        - Mean squared error
%}

global phi
% Update the current column of the design matrix
for i = 1:size(X,1)
         phi (i,neuron_idx) = rbf(X(i,:),center,gamma);
end

% MEAN -SQUARED ERROR

W = pinv([phi(:,1:neuron_idx) ones(size(phi,1),1)])*Y;
yhat = [phi(:,1:neuron_idx) ones(size(phi,1),1)]*W;
mse = sum((yhat - Y).^2)/size(Y,1);

end


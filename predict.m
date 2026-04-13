function yhat = predict(stats,x)
%{
INPUT:
    stats - Trained PSO–RBNN model structure
    x - Predictor input data
OUTPUT:
    yhat - Predicted function value
%}
% Initialize RBF activation matrix
phi = zeros(size(x,1),size(stats.centers,1));

% Compute RBF activations
for i = 1:size(x,1)
    for l = 1:size(stats.centers,1)
        phi (i,l) = rbf(x(i,:),stats.centers(l,:),stats.gamma);
    end
end
% Use selected neurons and add bias term
phi = [phi(:,1:stats.neurons) ones(size(phi,1),1)];

% Prediction
yhat = phi*stats.weights;

end
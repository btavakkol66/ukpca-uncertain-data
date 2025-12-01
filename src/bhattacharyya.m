function d = bhattacharyya(X1, X2)
% Estimate Bhattacharyya distance between two sets of samples X1 and X2

mu1 = mean(X1);
mu2 = mean(X2);
cov1 = cov(X1);
cov2 = cov(X2);

covAvg = 0.5 * (cov1 + cov2);
term1 = 0.125 * (mu1 - mu2) * (covAvg \ (mu1 - mu2)');  % Mahalanobis component
term2 = 0.5 * log(det(covAvg) / sqrt(det(cov1) * det(cov2)));  % Determinant component

d = term1 + term2;
end

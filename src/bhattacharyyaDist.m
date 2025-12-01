function d = bhattacharyyaDist(mu1, cov1, mu2, cov2)
    % Computes the Bhattacharyya distance between two Gaussian distributions
    cov_avg = (cov1 + cov2) / 2;
    
    % Regularize covariance if singular
    epsilon = 1e-6;
    cov1 = cov1 + epsilon * eye(size(cov1));
    cov2 = cov2 + epsilon * eye(size(cov2));
    cov_avg = cov_avg + epsilon * eye(size(cov_avg));
    
    term1 = 0.125 * (mu1 - mu2) * (cov_avg \ (mu1 - mu2)');
    term2 = 0.5 * log(det(cov_avg) / sqrt(det(cov1) * det(cov2)));
    d = real(term1 + term2);
end

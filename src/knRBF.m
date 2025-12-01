
function K = knRBF(X,Y,gamma)
% gamma=0.5;
% Gaussian (RBF) kernel K = exp(-|x-y|/(2s));
% Input:
%   X: d x nx data matrix
%   Y: d x ny data matrix
%   s: sigma of gaussian
% Ouput:
%   K: nx x ny kernel matrix
% Written by Mo Chen (sth4nth@gmail.com).
K=exp(-gamma .* pdist2(X,Y,'euclidean').^2);
  
end


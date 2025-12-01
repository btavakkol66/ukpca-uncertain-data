% UKPCA Simulation with True Skew-Normal Distributed Uncertain Objects

clear; close all; clc;

%% Parameters
NK = 50;
NT = 2 * NK;
p = 2;
UU = 50;
pp = 0.3;

L = [ones(NK,1); 2*ones(NK,1)];
radius1 = 0.1;
radius2 = 0.1;

%% Generate centers for two classes
r = 360 * rand(NK,1);
circle1 = radius1 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)];
r = 360 * rand(NK,1);
circle2 = radius2 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)];

X1 = circle1;
X2 = circle2;
X = [X1; X2];
sz1 = NK;
sz2 = NK;

%% Tunable Inverse Wishart parameters (per class)
% baseSigma1 = [1 0; 0 1];         % Class 1: positive correlation
% baseSigma2 = [1 0; 0 1];       % Class 2: negative correlation and different scale
baseSigma1 = [1 0; 0 1];         % Class 1: positive correlation
baseSigma2 = [2 0; 0 2]; 
df1 = 10;                           % Degrees of freedom for class 1
df2 = 10;                            % Degrees of freedom for class 2

%% Covariances and per-object skewness using inverse Wishart
sigma1 = zeros(sz1, p^2);
sigma2 = zeros(sz2, p^2);
for i = 1:sz1
    S1 = iwishrnd(baseSigma1, df1);
    sigma1(i,:) = reshape(S1, 1, p^2);
end
for i = 1:sz2
    S2 = iwishrnd(baseSigma2, df2);
    sigma2(i,:) = reshape(S2, 1, p^2);
end
sigma = [sigma1; sigma2];

% %% Covariances and per-object skewness using inverse Wishart
% sigma1 = zeros(sz1, p^2);
% sigma2 = zeros(sz2, p^2);
% df1 = 100000;
% df2 = 100000;
% for i = 1:sz1
%     S1 = iwishrnd(eye(p), df1) * (df1 - p - 1);
%     sigma1(i,:) = reshape(S1, 1, p^2);
% end
% for i = 1:sz2
%     S2 = iwishrnd(eye(p), df2) * (df2 - p - 1);
%     sigma2(i,:) = reshape(S2, 1, p^2);
% end
% sigma = [sigma1; sigma2];

%% Generate skew-normal uncertain objects with random skew per object
skew_level = 50;
x1 = cell(sz1, 1);
x2 = cell(sz2, 1);
for i = 1:sz1
    cov_i = reshape(sigma1(i,:), 2, 2);
    alpha_i = skew_level * (2 * rand(1,2) - 1);
    delta = (cov_i * alpha_i') / sqrt(1 + alpha_i * cov_i * alpha_i');
    tempX = zeros(UU, 2);
    for k = 1:UU
        z0 = randn;
        z = mvnrnd([0 0], cov_i);
        tempX(k,:) = X1(i,:) + abs(z0) * delta' + z;
    end
    x1{i} = tempX;
end
for i = 1:sz2
    cov_i = reshape(sigma2(i,:), 2, 2);
    alpha_i = skew_level * (2 * rand(1,2) - 1);
    delta = (cov_i * alpha_i') / sqrt(1 + alpha_i * cov_i * alpha_i');
    tempX = zeros(UU, 2);
    for k = 1:UU
        z0 = randn;
        z = mvnrnd([0 0], cov_i);
        tempX(k,:) = X2(i,:) + abs(z0) * delta' + z;
    end
    x2{i} = tempX;
end
x = [x1; x2];

%% Visualize generated skewed objects
figure;
hold on;
for i = 1:sz1
    scatter(x1{i}(:,1), x1{i}(:,2), 5, 'r', 'filled');
end
for i = 1:sz2
    scatter(x2{i}(:,1), x2{i}(:,2), 5, 'b', 'filled');
end
axis equal;
% title('Generated Skew-Normal Uncertain Objects (Per-Object Skewed)');
xlabel('X_1'); ylabel('X_2');
hold off;

%% Compute mean of each uncertain object
mx = zeros(NT, p);
for i = 1:NT
    mx(i,:) = mean(x{i});
end

%% Kernel matrix
K = zeros(NT, NT);
for i = 1:NT
    for j = 1:NT
        K(i,j) = kernel2(mx(i,:), mx(j,:));
    end
end

%% Second-order structure
Ud = cell(NT,1);
for i = 1:NT
    aa = zeros(2,2);
    for j = 1:NT
        covj = reshape(sigma(j,:), 2, 2);
        aa = aa + kernel2diff(mx(i,:), mx(j,:)) * covj;
    end
    Ud{i} = aa;
end
Nd = zeros(NT, NT);
for i = 1:NT
    for j = 1:NT
        Nd(i,j) = trace(Ud{i} * Ud{j}');
    end
end

%% Compute UKPCA projections
AA = (K + Nd) / NT;
AA2 = AA.^2;
[kV, kD] = eig(AA2);
y = kV .* K;
[~, a_order2] = sort(diag(kD), 'descend');
newy = y(:, a_order2);
Ukpca = newy(:, 1:2);

%% Compute KPCA for certain data (based on means only)
[Vc, Dc] = eig(K);
[~, ord] = sort(diag(Dc), 'descend');
Vc = Vc(:, ord);
Kpca = K * Vc(:, 1:2);

%% UKPCA + Decision Tree
Mdl = fitctree(real(Ukpca), L);
error = resubLoss(Mdl);
AccUKPCADT = 1 - error;
disp(['Accuracy (UKPCA + DT): ', num2str(AccUKPCADT)]);

%% KPCA + Decision Tree
Mdl2 = fitctree(real(Kpca), L);
error2 = resubLoss(Mdl2);
AccKPCADT = 1 - error2;
disp(['Accuracy (KPCA + DT): ', num2str(AccKPCADT)]);

%% UKNN Benchmark
hpartition = cvpartition(NT, 'HoldOut', pp);
idxTrain = training(hpartition);
idxTest = test(hpartition);
tblTrain = x(idxTrain);
tblTest = x(idxTest);
LTrain = L(idxTrain);
LTest = L(idxTest);
k = 1;
D = zeros(sum(idxTest), sum(idxTrain));
for i = 1:sum(idxTest)
    for j = 1:sum(idxTrain)
        D(i,j) = bhattacharyya(tblTest{i}, tblTrain{j});
    end
end
PL = zeros(sum(idxTest), 1);
for i = 1:size(D,1)
    [~, minIdx] = min(D(i,:));
    PL(i) = LTrain(minIdx);
end
AccUKNN = mean(PL == LTest);
disp(['Accuracy (UKNN): ', num2str(AccUKNN)]);

%% UNB Benchmark
covTrainC1 = cat(3, cov(cat(1, tblTrain{LTrain==1})));
covTrainC2 = cat(3, cov(cat(1, tblTrain{LTrain==2})));
covTC1 = mean(covTrainC1, 3);
covTC2 = mean(covTrainC2, 3);
PB = zeros(sum(idxTest), 2);
for i = 1:sum(idxTest)
    mu_i = mean(tblTest{i});
    sigma_i = diag(cov(tblTest{i}))';
    PB(i,1) = conditionalPROB(mu_i, sigma_i, mean(cell2mat(tblTrain(LTrain==1))), covTC1, [0.1, 0.1]);
    PB(i,2) = conditionalPROB(mu_i, sigma_i, mean(cell2mat(tblTrain(LTrain==2))), covTC2, [0.1, 0.1]);
end
Lnew = ones(sum(idxTest),1);
Lnew(PB(:,2) > PB(:,1)) = 2;
AccUNB = mean(Lnew == LTest);
disp(['Accuracy (UNB): ', num2str(AccUNB)]);

%% USVM Benchmark
uncertainty = 0.5 * ones(NT, 2);
lambda = 1;
L1 = double(L == 1);
L2 = double(L == 2);
[w1, b1] = svm_gsu(X, L1, uncertainty, lambda);
[w2, b2] = svm_gsu(X, L2, uncertainty, lambda);
Lsvm = zeros(NT,1);
for i = 1:NT
    if w1' * X(i,:)' >= 0
        Lsvm(i) = 1;
    elseif w2' * X(i,:)' >= 0
        Lsvm(i) = 2;
    end
end
AccUSVM = mean(Lsvm == L);
disp(['Accuracy (USVM): ', num2str(AccUSVM)]);

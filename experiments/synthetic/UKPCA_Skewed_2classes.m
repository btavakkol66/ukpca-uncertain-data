% UKPCA Simulation with True Skew-Normal Distributed Uncertain Objects

clear; close all; clc;

%% Parameters
NK = 5;
NT = 2 * NK;
p = 2;
UU = 100;
pp = 0.3;

L = [ones(NK,1); 2*ones(NK,1)];
radius1 = 0.01;
radius2 = 10;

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

%% Covariances using inverse Wishart
sigma1 = zeros(sz1, p^2);
sigma2 = zeros(sz2, p^2);
df1 = 100000;
df2 = 100000;
for i = 1:sz1
    S1 = iwishrnd(eye(p), df1) * (df1 - p - 1);
    sigma1(i,:) = reshape(S1, 1, p^2);
end
for i = 1:sz2
    S2 = iwishrnd(eye(p), df2) * (df2 - p - 1);
    sigma2(i,:) = reshape(S2, 1, p^2);
end
sigma = [sigma1; sigma2];

%% Define skewness directions
alpha1 = [0 0];
alpha2 = [-3 0];

%% Generate skew-normal uncertain objects using Azzalini's formulation
x1 = cell(sz1, 1);
x2 = cell(sz2, 1);
for i = 1:sz1
    cov_i = reshape(sigma1(i,:), 2, 2);
    delta = (cov_i * alpha1') / sqrt(1 + alpha1 * cov_i * alpha1');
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
    delta = (cov_i * alpha2') / sqrt(1 + alpha2 * cov_i * alpha2');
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
title('Generated Skew-Normal Uncertain Objects');
xlabel('X_1'); ylabel('X_2');
hold off;

%% Continue with rest of code (PCA, UKPCA, classifiers, etc.)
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
    aa = 0;
    for j = 1:NT
        covj = reshape(sigma(j,:), 2, 2);
        aa = aa + kernel2diff(mx(i,:), mx(j,:)) * trace(covj);
    end
    Ud{i} = aa;
end
Udm = cell2mat(Ud);
Nd = Udm * Udm';

%% Compute UKPCA projections
AA = (K + pinv(K) * Nd) / NT;
AA2 = AA.^2;
[kV, kD] = eig(AA2);
y = kV .* K;
[~, a_order2] = sort(diag(kD), 'descend');
newy = y(:, a_order2);
Ukpca = newy(:, 1:2);

%% UKPCA + Decision Tree
Mdl = fitctree(real(Ukpca), L);
CVSVMModel = crossval(Mdl, 'Holdout', pp);
error = resubLoss(Mdl);
AccUKPCADT = 1 - error;

%% Benchmark: UKNN
k = 1;
hpartition = cvpartition(NT, 'Holdout', pp);
idxTrain = training(hpartition);
idxTest = test(hpartition);
tblTrain = x(idxTrain);
tblTest = x(idxTest);
LTrain = L(idxTrain);
LTest = L(idxTest);

D = zeros(sum(idxTest), sum(idxTrain));
for i = 1:sum(idxTest)
    for j = 1:sum(idxTrain)
        D(i,j) = 0.25 * (mean(tblTest{i}) - mean(tblTrain{j})) / ...
            (cov(tblTest{i}) + cov(tblTrain{j})) * (mean(tblTest{i}) - mean(tblTrain{j}))' + ...
            0.125 * log(det(0.5 * (cov(tblTest{i}) + cov(tblTrain{j}))) / ...
            sqrt(det(cov(tblTest{i})) * det(cov(tblTrain{j}))));
    end
end
PL = mode(LTrain(knnsearch(D', D'))');
AccUKNN = mean(PL == LTest);

%% Benchmark: UNB (fixed indexing issue)
H1 = [0.01 0.01]; H2 = [0.1 0.1];
TrainC1 = tblTrain(LTrain==1);
TrainC2 = tblTrain(LTrain==2);
covListC1 = cellfun(@cov, TrainC1, 'UniformOutput', false);
covListC2 = cellfun(@cov, TrainC2, 'UniformOutput', false);
covTC1 = {mean(cat(3, covListC1{:}), 3)};
covTC2 = {mean(cat(3, covListC2{:}), 3)};
PB = zeros(sum(idxTest), 2);
for i = 1:sum(idxTest)
    PB(i,1) = conditionalPROB(mean(tblTest{i}), diag(cov(tblTest{i}))', mean(cat(1, TrainC1{:})), covTC1{:}, H1);
    PB(i,2) = conditionalPROB(mean(tblTest{i}), diag(cov(tblTest{i}))', mean(cat(1, TrainC2{:})), covTC2{:}, H2);
end
[~, Lnb] = max(PB, [], 2);
AccUNB = mean(Lnb == LTest);

%% Benchmark: USVM (approximate, based on center only)
uncertainty = 0.5 * ones(NT, 2);
lambda = 1;
L1 = double(L==1);
L2 = double(L==2);
[w1, b1] = svm_gsu(mx, L1, uncertainty, lambda);
[w2, b2] = svm_gsu(mx, L2, uncertainty, lambda);
Lsvm = zeros(NT, 1);
for i = 1:NT
    if w1' * mx(i,:)' >= 0
        Lsvm(i) = 1;
    elseif w2' * mx(i,:)' >= 0
        Lsvm(i) = 2;
    end
end
AccUSVM = mean(Lsvm(idxTest) == LTest);

%% Display all accuracies
disp(['Accuracy (UKPCA + DT): ', num2str(AccUKPCADT)]);
disp(['Accuracy (UKNN): ', num2str(AccUKNN)]);
disp(['Accuracy (UNB): ', num2str(AccUNB)]);
disp(['Accuracy (USVM): ', num2str(AccUSVM)]);


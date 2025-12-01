% UKPCA Simulation with True Skew-Normal Distributed Uncertain Objects (5-class version)

clear; close all; clc;

%% Parameters
NK = 200;
NT = 5 * NK;
p = 2;
UU = 50;
pp = 0.3;

L = [ones(NK,1); 2*ones(NK,1); 3*ones(NK,1); 4*ones(NK,1); 5*ones(NK,1)];
radius1 = 0.1;
radius2 = 0.1;
radius3 = 0.1;
radius4 = 0.1;
radius5 = 0.1;

%% Generate centers for five classes
r = 360 * rand(NK,1);
circle1 = radius1 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)];
r = 360 * rand(NK,1);
circle2 = radius2 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)] + 0.2;
r = 360 * rand(NK,1);
circle3 = radius3 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)] + 0.4;
r = 360 * rand(NK,1);
circle4 = radius4 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)] + 0.6;
r = 360 * rand(NK,1);
circle5 = radius5 .* [sin(r)+0.1*randn(NK,1), cos(r)+0.1*randn(NK,1)] + 0.8;

X1 = circle1;
X2 = circle2;
X3 = circle3;
X4 = circle4;
X5 = circle5;
X = [X1; X2; X3; X4; X5];

%% Inverse Wishart base covariance for each class
baseSigma1 = [1 0; 0 1];
baseSigma2 = [2 0; 0 2];
baseSigma3 = [3 0; 0 3];
baseSigma4 = [4 0; 0 4];
baseSigma5 = [5 0; 0 5];
df1 = 10;
df2 = 10;
df3 = 10;
df4 = 10;
df5 = 10;

%% Covariances per class
sigma1 = zeros(NK, p^2);
sigma2 = zeros(NK, p^2);
sigma3 = zeros(NK, p^2);
sigma4 = zeros(NK, p^2);
sigma5 = zeros(NK, p^2);
for i = 1:NK
    sigma1(i,:) = reshape(iwishrnd(baseSigma1, df1), 1, p^2);
    sigma2(i,:) = reshape(iwishrnd(baseSigma2, df2), 1, p^2);
    sigma3(i,:) = reshape(iwishrnd(baseSigma3, df3), 1, p^2);
    sigma4(i,:) = reshape(iwishrnd(baseSigma4, df4), 1, p^2);
    sigma5(i,:) = reshape(iwishrnd(baseSigma5, df5), 1, p^2);
end
sigma = [sigma1; sigma2; sigma3; sigma4; sigma5];

%% Generate skew-normal uncertain objects
skew_level = 10;
x1 = cell(NK, 1);
x2 = cell(NK, 1);
x3 = cell(NK, 1);
x4 = cell(NK, 1);
x5 = cell(NK, 1);
for i = 1:NK
    for classIdx = 1:5
        cov_i = reshape(eval(sprintf('sigma%d(i,:)', classIdx)), 2, 2);
        alpha_i = skew_level * (2 * rand(1,2) - 1);
        delta = (cov_i * alpha_i') / sqrt(1 + alpha_i * cov_i * alpha_i');
        tempX = zeros(UU, 2);
        for k = 1:UU
            z0 = randn;
            z = mvnrnd([0 0], cov_i);
            tempX(k,:) = eval(sprintf('X%d(i,:)', classIdx)) + abs(z0) * delta' + z;
        end
        eval(sprintf('x%d{i} = tempX;', classIdx));
    end
end
x = [x1; x2; x3; x4; x5];

%% Visualization
% figure; hold on;
% colors = {'r', 'b', 'g', 'm', 'c'};
% for i = 1:NK
%     for classIdx = 1:5
%         scatter(eval(sprintf('x%d{i}', classIdx))(:,1), eval(sprintf('x%d{i}', classIdx))(:,2), 5, colors{classIdx}, 'filled');
%     end
% end
% axis equal;
% xlabel('X_1'); ylabel('X_2');
% hold off;

%% Placeholder: Add KPCA, UKPCA, UKNN, UNB, USVM classification and evaluation below
% Use existing benchmark code logic and adapt for 5-class label vector L

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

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


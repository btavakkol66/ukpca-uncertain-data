% UKPCA with EEG Trials from BCI Competition III (ds1a/ds1b)

clear; close all; clc;

%% Load EEG Data from .cnt field and extract trials using marker info
S1 = load('BCICIV_calib_ds1a.mat');
S2 = load('BCICIV_calib_ds1b.mat');

cnt1 = double(S1.cnt); % [samples x channels]
cnt2 = double(S2.cnt);
mrk1 = S1.mrk;
mrk2 = S2.mrk;
fs = S1.nfo.fs; % Sampling frequency

% Parameters for epoching
window_size = 1 * fs; % 1 second window

% Extract trials from dataset 1
numTrials1 = length(mrk1.pos);
Xtrain = zeros(numTrials1, 59, window_size);
Ytrain = zeros(numTrials1, 1);
validCount1 = 0;
for i = 1:numTrials1
    pos = mrk1.pos(i);
    if pos + window_size - 1 <= size(cnt1,1)
        labelVal = mrk1.y(i);
        if labelVal == 1
            label = 1;
        elseif labelVal == -1
            label = 2;
        else
            continue;
        end
        validCount1 = validCount1 + 1;
        Xtrain(validCount1,:,:) = cnt1(pos:pos+window_size-1, :)';
        Ytrain(validCount1) = label;
    end
end
Xtrain = Xtrain(1:validCount1,:,:);
Ytrain = Ytrain(1:validCount1);

% Extract trials from dataset 2
numTrials2 = length(mrk2.pos);
Xtest = zeros(numTrials2, 59, window_size);
Ytest = zeros(numTrials2, 1);
validCount2 = 0;
for i = 1:numTrials2
    pos = mrk2.pos(i);
    if pos + window_size - 1 <= size(cnt2,1)
        labelVal = mrk2.y(i);
        if labelVal == 1
            label = 1;
        elseif labelVal == -1
            label = 2;
        else
            continue;
        end
        validCount2 = validCount2 + 1;
        Xtest(validCount2,:,:) = cnt2(pos:pos+window_size-1, :)';
        Ytest(validCount2) = label;
    end
end
Xtest = Xtest(1:validCount2,:,:);
Ytest = Ytest(1:validCount2);

%% Feature extraction: mean and covariance for each trial
UUtrain = size(Xtrain, 1);
UUtest = size(Xtest, 1);
meanTrain = zeros(UUtrain, 59);
meanTest = zeros(UUtest, 59);
covTrain = zeros(UUtrain, 59*59);
covTest = zeros(UUtest, 59*59);
for i = 1:UUtrain
    trial = squeeze(Xtrain(i,:,:))';
    meanTrain(i,:) = mean(trial);
    covTrain(i,:) = reshape(cov(trial), 1, []);
end
for i = 1:UUtest
    trial = squeeze(Xtest(i,:,:))';
    meanTest(i,:) = mean(trial);
    covTest(i,:) = reshape(cov(trial), 1, []);
end

%% Normalize mean features before kernel computation
meanTrain = zscore(meanTrain);
meanTest = zscore(meanTest);

%% Kernel computation (Gaussian RBF)
sigma_k = 30;
kernel = @(x, y) exp(-norm(x - y)^2 / (2 * sigma_k^2));

Ktrain = zeros(UUtrain, UUtrain);
for i = 1:UUtrain
    for j = 1:UUtrain
        Ktrain(i,j) = kernel(meanTrain(i,:), meanTrain(j,:));
    end
end

% Center the kernel matrix
oneN = ones(UUtrain, UUtrain) / UUtrain;
Ktrain_centered = Ktrain - oneN * Ktrain - Ktrain * oneN + oneN * Ktrain * oneN;

%% Second-order structure matrix
Ud = cell(UUtrain,1);
for i = 1:UUtrain
    aa = zeros(59,59);
    for j = 1:UUtrain
        aa = aa + kernel(meanTrain(i,:), meanTrain(j,:)) * reshape(covTrain(j,:), 59, 59);
    end
    Ud{i} = aa;
end
Nd = zeros(UUtrain, UUtrain);
for i = 1:UUtrain
    for j = 1:UUtrain
        Nd(i,j) = trace(Ud{i} * Ud{j}');
    end
end

%% UKPCA projection
d_kpca = 59;
AA = (Ktrain_centered + Nd) / UUtrain;
AA2 = AA.^2;
[kV, kD] = eig(AA2);
[~, ord] = sort(diag(kD), 'descend');
kV = kV(:, ord);
y = Ktrain_centered * kV;
Ukpca_train = y(:, 1:d_kpca);

% Project test data to UKPCA subspace
Ktest = zeros(UUtest, UUtrain);
for i = 1:UUtest
    for j = 1:UUtrain
        Ktest(i,j) = kernel(meanTest(i,:), meanTrain(j,:));
    end
end
Ktest_centered = Ktest - oneN * Ktrain - Ktest * oneN + oneN * Ktrain * oneN;
Ukpca_test = Ktest_centered * kV(:, 1:d_kpca);

%% KPCA projection (mean only)
[Vc, Dc] = eig(Ktrain_centered);
[~, ordc] = sort(diag(Dc), 'descend');
Vc = Vc(:, ordc);
Kpca_train = Ktrain_centered * Vc(:, 1:d_kpca);
Kpca_test = Ktest_centered * Vc(:, 1:d_kpca);

%% Classifiers: Decision Tree
model_ukpca = fitctree(Ukpca_train, Ytrain);
pred_ukpca = predict(model_ukpca, Ukpca_test);
acc_ukpca = mean(pred_ukpca == Ytest);
disp(['Accuracy (UKPCA + DT): ', num2str(acc_ukpca)]);

model_kpca = fitctree(Kpca_train, Ytrain);
pred_kpca = predict(model_kpca, Kpca_test);
acc_kpca = mean(pred_kpca == Ytest);
disp(['Accuracy (KPCA + DT): ', num2str(acc_kpca)]);

%% UKNN Benchmark
k = 2;
D = zeros(UUtest, UUtrain);
for i = 1:UUtest
    for j = 1:UUtrain
        mu1 = meanTest(i,:);
        mu2 = meanTrain(j,:);
        cov1 = reshape(covTest(i,:), 59, 59);
        cov2 = reshape(covTrain(j,:), 59, 59);
        D(i,j) = bhattacharyyaDist(mu1, cov1, mu2, cov2);
    end
end
PL = zeros(UUtest,1);
for i = 1:UUtest
    [~, idx] = min(D(i,:));
    PL(i) = Ytrain(idx);
end
acc_uknn = mean(PL == Ytest);
disp(['Accuracy (UKNN): ', num2str(acc_uknn)]);

%% UNB Benchmark
C1 = cov(cat(1, reshape(Xtrain(Ytrain==1,:,:), [], 59)));
C2 = cov(cat(1, reshape(Xtrain(Ytrain==2,:,:), [], 59)));
mu1 = mean(meanTrain(Ytrain==1,:));
mu2 = mean(meanTrain(Ytrain==2,:));
PB = zeros(UUtest, 2);
for i = 1:UUtest
    mu_i = meanTest(i,:);
    PB(i,1) = mvnpdf(mu_i, mu1, C1);
    PB(i,2) = mvnpdf(mu_i, mu2, C2);
end
Lnew = ones(UUtest,1);
Lnew(PB(:,2) > PB(:,1)) = 2;
acc_unb = mean(Lnew == Ytest);
disp(['Accuracy (UNB): ', num2str(acc_unb)]);

%% USVM Benchmark
lambda = 1;
uncertainty = 0.5 * ones(UUtrain, 59);
L1 = double(Ytrain == 1);
L2 = double(Ytrain == 2);
[w1, b1] = svm_gsu(meanTrain, L1, uncertainty, lambda);
[w2, b2] = svm_gsu(meanTrain, L2, uncertainty, lambda);
Lsvm = zeros(UUtest,1);
for i = 1:UUtest
    s1 = w1' * meanTest(i,:)' + b1;
    s2 = w2' * meanTest(i,:)' + b2;
    if s1 >= 0 && s2 < 0
        Lsvm(i) = 1;
    elseif s2 >= 0 && s1 < 0
        Lsvm(i) = 2;
    else
        Lsvm(i) = double(s1 > s2) + 1;
    end
end
acc_usvm = mean(Lsvm == Ytest);
disp(['Accuracy (USVM): ', num2str(acc_usvm)]);

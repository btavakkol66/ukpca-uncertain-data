% UKPCA with EEG Trials from BCI Competition III (ds1a)

clear; close all; clc;

%% Load EEG Data from .cnt field and extract trials using marker info
S1 = load('BCICIV_calib_ds1g.mat');
cnt1 = double(S1.cnt); % [samples x channels]
mrk1 = S1.mrk;
fs = S1.nfo.fs; % Sampling frequency

% Parameters for epoching
window_size = 1 * fs; % 1 second window

% Extract trials from dataset 1
numTrials1 = length(mrk1.pos);
X = zeros(numTrials1, 59, window_size);
Y = zeros(numTrials1, 1);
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
        X(validCount1,:,:) = cnt1(pos:pos+window_size-1, :)';
        Y(validCount1) = label;
    end
end
X = X(1:validCount1,:,:);
Y = Y(1:validCount1);

%% Feature extraction: mean and covariance for each trial
UU = size(X, 1);
meanX = zeros(UU, 59);
covX = zeros(UU, 59*59);
for i = 1:UU
    trial = squeeze(X(i,:,:))';
    meanX(i,:) = mean(trial);
    covX(i,:) = reshape(cov(trial), 1, []);
end

%% Normalize mean features before kernel computation
meanX = zscore(meanX);

%% Cross-validation setup
K = 5;
cv = cvpartition(Y, 'KFold', K);
sigma_k = 30;
d_kpca = 59;
k = 2;

acc_ukpca = zeros(K,1);
acc_kpca = zeros(K,1);
acc_uknn = zeros(K,1);
acc_unb = zeros(K,1);
acc_usvm = zeros(K,1);

for fold = 1:K
    train_idx = training(cv, fold);
    test_idx = test(cv, fold);

    meanTrain = meanX(train_idx,:);
    meanTest = meanX(test_idx,:);
    covTrain = covX(train_idx,:);
    covTest = covX(test_idx,:);
    Ytrain = Y(train_idx);
    Ytest = Y(test_idx);
    UUtrain = length(Ytrain);
    UUtest = length(Ytest);

    %% Kernel computation (Gaussian RBF)
    kernel = @(x, y) exp(-norm(x - y)^2 / (2 * sigma_k^2));
    Ktrain = zeros(UUtrain, UUtrain);
    for i = 1:UUtrain
        for j = 1:UUtrain
            Ktrain(i,j) = kernel(meanTrain(i,:), meanTrain(j,:));
        end
    end
    oneN_train = ones(UUtrain, UUtrain) / UUtrain;
    Ktrain_centered = Ktrain - oneN_train * Ktrain - Ktrain * oneN_train + oneN_train * Ktrain * oneN_train;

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
    AA = (Ktrain_centered + Nd) / UUtrain;
    AA2 = AA.^2;
    [kV, kD] = eig(AA2);
    [~, ord] = sort(diag(kD), 'descend');
    kV = kV(:, ord);
    y = Ktrain_centered * kV;
    Ukpca_train = y(:, 1:d_kpca);

    Ktest = zeros(UUtest, UUtrain);
    for i = 1:UUtest
        for j = 1:UUtrain
            Ktest(i,j) = kernel(meanTest(i,:), meanTrain(j,:));
        end
    end
    oneN_test = ones(UUtest, UUtrain) / UUtrain;
    Ktest_centered = Ktest - oneN_test * Ktrain - Ktest * oneN_train + oneN_test * Ktrain * oneN_train;
    Ukpca_test = Ktest_centered * kV(:, 1:d_kpca);

    %% KPCA projection
    [Vc, Dc] = eig(Ktrain_centered);
    [~, ordc] = sort(diag(Dc), 'descend');
    Vc = Vc(:, ordc);
    Kpca_train = Ktrain_centered * Vc(:, 1:d_kpca);
    Kpca_test = Ktest_centered * Vc(:, 1:d_kpca);

    %% Decision Tree
    model_ukpca = fitctree(Ukpca_train, Ytrain);
    pred_ukpca = predict(model_ukpca, Ukpca_test);
    acc_ukpca(fold) = mean(pred_ukpca == Ytest);

    model_kpca = fitctree(Kpca_train, Ytrain);
    pred_kpca = predict(model_kpca, Kpca_test);
    acc_kpca(fold) = mean(pred_kpca == Ytest);

    %% UKNN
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
    acc_uknn(fold) = mean(PL == Ytest);

    %% UNB
    C1 = cov(cat(1, reshape(X(train_idx(Ytrain==1),:,:), [], 59)));
    C2 = cov(cat(1, reshape(X(train_idx(Ytrain==2),:,:), [], 59)));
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
    acc_unb(fold) = mean(Lnew == Ytest);

    %% USVM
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
    acc_usvm(fold) = mean(Lsvm == Ytest);
end

fprintf('\nAverage Accuracies across %d folds:\n', K);
fprintf('UKPCA + DT: %.3f\n', mean(acc_ukpca));
fprintf('KPCA + DT: %.3f\n', mean(acc_kpca));
fprintf('UKNN: %.3f\n', mean(acc_uknn));
fprintf('UNB: %.3f\n', mean(acc_unb));
fprintf('USVM: %.3f\n', mean(acc_usvm));

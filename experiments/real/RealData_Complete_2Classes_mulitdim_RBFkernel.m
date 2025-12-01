
clear; close all; clc;

p=2;
dim=p;
UU=500;
pp=0.3;
A=xlsread('jaystoy.xlsx',1);
[NT,ncol]=size(A);


% uncomment the below line for data sets with undefined labels column (like spiral2) 
X=A(:,1:ncol-1);
L=A(:,ncol);

% for spiral or data sets with no separate labels column:
% X=A(:,1:ncol);
% L=[ones(NT/2,1);2*ones(NT/2,1)];
%%
[sz1,a1]=size(L(L==1));
[sz2,a2]=size(L(L==2));
% [sz3,a3]=size(L(L==3));
%%
X1=zeros(sz1,p);
X2=zeros(sz2,p);
% X3=zeros(sz3,p);
    j=0;
    k=0;
    m=0;
    
for i=1:NT

    if L(i,1)==1
        j=j+1;
        X1(j,:)=X(i,:);
    elseif L(i,1)==2
        k=k+1;
        X2(k,:)=X(i,:);
%     else
%         m=m+1;
%        X3(m,:)=X(i,:); 
    end
end



sigma1=zeros(sz1,p^2);
sigma2=zeros(sz2,p^2);
% sigma3=zeros(sz3,p^2);

df1=100000;
df2=100000;
% df3=100000;

for i=1:sz1
    
S1=iwishrnd(0.1*eye(p),df1)*(df1-p-1);
sigma1(i,:)=reshape(S1,1,p^2);

end

for i=1:sz2

S2=iwishrnd(0.5*eye(p),df2)*(df2-p-1);
sigma2(i,:)=reshape(S2,1,p^2);

end

% for i=1:sz3
% S3=iwishrnd([0.0001,0;0,0.0001],df3)*(df3-p-1);
% sigma3(i,:)=reshape(S3,1,p^2);
% end


 sigma=[sigma1;sigma2];

%  sigma=[sigma1;sigma2;sigma3];

x1=cell(sz1,1);
x2=cell(sz2,1);
% x3=cell(sz3,1);


for i=1:sz1
  
x1{i}=mvnrnd(X1(i,:),reshape(sigma1(i,:),p,p),UU);

end

for i=1:sz2

x2{i}=mvnrnd(X2(i,:),reshape(sigma2(i,:),p,p),UU);

end

% for i=1:sz3
% 
% x3{i}=mvnrnd(X3(i,:),reshape(sigma3(i,:),2,2),UU);
% end



% x=[x1;x2;x3];

x=[x1;x2];


mx=zeros(NT,p);
for i=1:NT
    mx(i,:)=mean(x{i}(:,:));
end



K=zeros(NT,NT);
for i=1:NT
    for j=1:NT
K(i,j)=knRBF(mx(i,:),mx(j,:),0.5);
% K(i,j)=kernel2(X(i,:),X(j,:));
    end
end

Ud=cell(NT,1);
% Nd=zeros(NT,NT);

for i=1:NT
    aa=0;
    for j=1:NT
        [V,D]=eig(reshape(sigma(j,:),p,p));

%     aa=aa+kernel2diff(X(i,:),X(j,:))*V*(D.^0.5);
 aa=aa+knRBFDiff2(mx(i,:),mx(j,:),0.5)*V*(D.^0.5);

    end
Ud{i}=aa;    
    
end
Udm=cell2mat(Ud);
Nd=Udm*Udm';

CCOV=cov(X);
[V,D]=eig(CCOV);
% V=sort(D,'descend');
[a_sorted, a_order]=sort(diag(D),'descend');
newV=V(:,a_order);

Cpca=X*newV;


% AA=(inv(K))*(K.^2+Nd); %%% dot or no dot for K-squared??
AA=(K+(K\Nd))/NT; % this formula is theoritically correct but practically incorrect.
% AA=(K*K+Nd); % this is theoritically incorrect 
% AA=K\(K.^2+Nd);

% AA2=AA.*conj(AA);  % it would have been amazing if this was possible

AA2=AA.^2;

% AA2=(AA + AA.')/2;
[kV,kD]=eig(AA2);

% kD=real(kD); % convert complex numbers to real numbers
% kV=real(kV);

y=kV.*K;

% y=zeros(NT,NT);
% for i=1:NT
% for j=1:NT
%     y(i,j)=kV(i,j)*K(i,j);
% end
% end

[a_sorted2, a_order2]=sort(diag(kD),'descend');
 newy=y(:,a_order2);
% newy=y(a_order2,:);


% Ukpca=newy*X;
% Ukpca=X*newy(1:2,1:2);
% Ukpca=kV*X;


Ukpca=newy(:,1:p); % this is the correct version. Tested with certain PCA and generated correct chart.
% this is basically the projection of the data onto the principal components 

%% Plot

for i=1:sz1
    
    
% scatter(mean(x1{i}(:,1)),mean(x1{i}(:,2)),'r');
hold 'on'
% Get the coordinates of the data mean

%covariance= reshape(sigma1(i,:),2,2);

covariance=cov(x1{i});
[eigenvec, eigenval ] = eig(covariance);

% Get the index of the largest eigenvector
[largest_eigenvec_ind_c, r] = find(eigenval == max(max(eigenval)));
largest_eigenvec = eigenvec(:, largest_eigenvec_ind_c);

% Get the largest eigenvalue
largest_eigenval = max(max(eigenval));

% Get the smallest eigenvector and eigenvalue
if(largest_eigenvec_ind_c == 1)
    smallest_eigenval = max(eigenval(:,2));
    smallest_eigenvec = eigenvec(:,2);
else
    smallest_eigenval = max(eigenval(:,1));
    smallest_eigenvec = eigenvec(1,:);
end

% Calculate the angle between the x-axis and the largest eigenvector
angle = atan2(largest_eigenvec(2), largest_eigenvec(1));

% This angle is between -pi and pi.
% Let's shift it such that the angle is between 0 and 2pi
if(angle < 0)
    angle = angle + 2*pi;
end




avg =mean(x1{i}(:,:));

% Get the 95% confidence interval error ellipse
chisquare_val = 2.4477;
theta_grid = linspace(0,2*pi);
phi = angle;
X0=avg(1);
Y0=avg(2);
a=chisquare_val*sqrt(largest_eigenval);
b=chisquare_val*sqrt(smallest_eigenval);

% the ellipse in x and y coordinates 
ellipse_x_r  = a*cos( theta_grid );
ellipse_y_r  = b*sin( theta_grid );

%Define a rotation matrix
R = [ cos(phi) sin(phi); -sin(phi) cos(phi) ];

%let's rotate the ellipse to some angle phi
r_ellipse = [ellipse_x_r;ellipse_y_r]' * R;

% Draw the error ellipse
plot(r_ellipse(:,1) + X0,r_ellipse(:,2) + Y0,'-','Color', 'r')
hold on;


%%%%
% text(avg(:,1),avg(:,2), uij(i,:))
end

hold on

for i=1:sz2
    
    
% scatter(mean(x2{i}(:,1)),mean(x2{i}(:,2)),'b');
hold 'on'
% Get the coordinates of the data mean

%covariance= reshape(sigma1(i,:),2,2);x

covariance=cov(x2{i});
[eigenvec, eigenval ] = eig(covariance);

% Get the index of the largest eigenvector
[largest_eigenvec_ind_c, r] = find(eigenval == max(max(eigenval)));
largest_eigenvec = eigenvec(:, largest_eigenvec_ind_c);

% Get the largest eigenvalue
largest_eigenval = max(max(eigenval));

% Get the smallest eigenvector and eigenvalue
if(largest_eigenvec_ind_c == 1)
    smallest_eigenval = max(eigenval(:,2));
    smallest_eigenvec = eigenvec(:,2);
else
    smallest_eigenval = max(eigenval(:,1));
    smallest_eigenvec = eigenvec(1,:);
end

% Calculate the angle between the x-axis and the largest eigenvector
angle = atan2(largest_eigenvec(2), largest_eigenvec(1));

% This angle is between -pi and pi.
% Let's shift it such that the angle is between 0 and 2pi
if(angle < 0)
    angle = angle + 2*pi;
end




avg =mean(x2{i}(:,:));

% Get the 95% confidence interval error ellipse
chisquare_val = 2.4477;
theta_grid = linspace(0,2*pi);
phi = angle;
X0=avg(1);
Y0=avg(2);
a=chisquare_val*sqrt(largest_eigenval);
b=chisquare_val*sqrt(smallest_eigenval);

% the ellipse in x and y coordinates 
ellipse_x_r  = a*cos( theta_grid );
ellipse_y_r  = b*sin( theta_grid );

%Define a rotation matrix
R = [ cos(phi) sin(phi); -sin(phi) cos(phi) ];

%let's rotate the ellipse to some angle phi
r_ellipse = [ellipse_x_r;ellipse_y_r]' * R;

% Draw the error ellipse
plot(r_ellipse(:,1) + X0,r_ellipse(:,2) + Y0,'-','Color', 'b')
hold on;


end

hold('on')


%% eigenvector graphs
quiver(X(1,1),X(1,2),V(1,2),V(2,2),'b') % in matlab, the eigen vectors are not sorted. 
%so here the 2nd eigenvector corresponds to the largest eigen value. Try D
%and UD in the command window to check the eigenvalues
quiver(X(1,1),X(1,2),kV(1,2),kV(2,2),'r')
%%
figure
scatter(Cpca(1:sz1,1),Cpca(1:sz1,2),'r','.')
hold on
scatter(Cpca(sz1+1:sz1+sz2,1),Cpca(sz1+1:sz1+sz2,2),'b','.')
hold on
title('certain pca')

% figure
% scatter(Ukpca(1:NK,1),Ukpca(1:NK,2),'r','.')
% hold on
% scatter(Ukpca(NK+1:2*NK,1),Ukpca(NK+1:2*NK,2),'b','.')
% title('uncertain kpca')

figure
scatter(Ukpca(1:sz1,1),Ukpca(1:sz1,2),'r','.')
hold on
scatter(Ukpca(sz1+1:sz1+sz2,1),Ukpca(sz1+1:sz1+sz2,2),'b','.')
hold on
title('uncertain kpca')


%% UKPCA+DT

% Mdl = fitcecoc(real(Ukpca),L);

Mdl = fitctree(real(Ukpca),L);
CVSVMModel=crossval(Mdl,'Holdout',pp);
error = resubLoss(Mdl);
AccUKPCADT=1-error

%%%%%%%
% %%Compute KPCA for certain data (based on means only)
[Vc, Dc] = eig(K);
[~, ord] = sort(diag(Dc), 'descend');
Vc = Vc(:, ord);
Kpca = K * Vc(:, 1:2);

Mdl2 = fitctree(real(Kpca), L);
error2 = resubLoss(Mdl2);
AccKPCADT = 1 - error2
% disp(['Accuracy (KPCA + DT): ', num2str(AccKPCADT)]);
%%%%%%%%%

%% uncertain knn HoldOut cross-validation
k=3;

%% k-fold cross-validation

hpartition = cvpartition(NT,'Holdout',pp); % Nonstratified partition
idxTrain = training(hpartition);
tblTrain = x(idxTrain,:);
idxNew = test(hpartition);
tblNew = x(idxNew,:);


%%

for i=1:floor(NT*(pp))
    for j=1:(NT-floor(NT*pp))
%         D(i,j)=(0.25*(mx(tblNew(i,:)))-mx(tblTrain(j,:)))/(cov(x{i}(:,:))+(cov(x{j}(:,:))))*(mx(i,:)-mx(j,:))'+(0.125*log((det(0.5*((cov(x{j}(:,:))+(cov(x{i}(:,:))))))/(((det(cov(x{j}(:,:)))*det(cov(x{i}(:,:)))).^0.5))))));
          D(i,j)=(0.25*(mean(tblNew{i})-mean(tblTrain{j}))/(cov(tblNew{i}(:,:))+(cov(tblTrain{j}(:,:))))*(mean(tblNew{i})-mean(tblTrain{j}))'+(0.125*log((det(0.5*((cov(tblNew{i}(:,:))+(cov(tblTrain{j}(:,:))))))/(((det(cov(tblNew{i}(:,:)))*det(cov(tblTrain{j}(:,:)))).^0.5))))));

    end
end
% PL=zeros(NT*pp,1);
PL=zeros(floor(NT*pp),1);
accknn=zeros(floor(NT*pp),1);
for i=1:floor(NT*pp)
 [smallestNElements smallestNIdx]=getNElementss(D(i,:),k);
 L2=L(smallestNIdx);
 PL(i,1)=mode(L2);
 L3=L(idxNew,1);
 if PL(i,1)==L3(i,1)
     accknn(i,1)=1;
 end
end

AccKNN=mean(accknn)


%% Classification with uncertain naive Bayesian (Ren et al. (2009))
H1=0.001*eye(p);
H2=0.001*eye(p);

LTrain=L(idxTrain,1);
LTest=L(idxNew,1);

[ssz1,mm]=size(LTrain(LTrain==1));
[ssz2,mm]=size(LTrain(LTrain==2));


TrainC1=cell(ssz1,1); covTrainC1=cell(ssz1,1);
TrainC2=cell(ssz2,1); covTrainC2=cell(ssz2,1);


    j=0;
    k=0;


% for i=1:NT*(1-pp) 
for i=1:(NT-floor(NT*pp)) 

   if LTrain(i,1)==1
       j=j+1;
       TrainC1{j}=tblTrain{i};
       covTrainC1{j}=cov(TrainC1{j});
   elseif LTrain(i,1)==2
       k=k+1;
       TrainC2{k}=tblTrain{i};
       covTrainC2{k}=cov(TrainC2{k});

   end
end

% covTC1=mean(cell2mat(covTrainC1));
% covTC2=mean(cell2mat(covTrainC2));
% covTC3=mean(cell2mat(covTrainC3));

covTC1={mean(cat(3,covTrainC1{:}),3)};
covTC2={mean(cat(3,covTrainC2{:}),3)};


PB=zeros(floor(NT*pp),2);
 for i=1:(NT*pp)
    PB(i,1)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC1)),covTC1{:},H1);
    PB(i,2)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC2)),covTC2{:},H2);
 end

 Lnew=zeros(floor(NT*pp),1);
for i=1:NT*pp
    if PB(i,1)==max(PB(i,:))
        Lnew(i,1)=1;
    elseif PB(i,2)==max(PB(i,:))
        Lnew(i,1)=2;

    end
end
    accUNB=zeros(floor(NT*pp),1);
for i=1:NT*pp
 if PL(i,1)==Lnew(i,1)
     accUNB(i,1)=1;
 end
end

AccUNB=mean(accUNB)


%% uncertain SVM

uncertainty=0.5*ones(NT,p);
lambda=1;

L1=(L==1); %L1(L1==0)= -1;
L2=(L==2); %L2(L2==0)= -1;

%     
 [w1, b1]=svm_gsu(X,L1,uncertainty,lambda);
 [w2, b2]=svm_gsu(X,L2,uncertainty,lambda);
 
 Lsvm=zeros(NT,1);
 for i=1:NT
     if w1'*X(i,:)'>=0
         Lsvm(i,1)=1;
     elseif w2'*X(i,:)'>=0
         Lsvm(i,1)=2;
     end
 end
         
     accUSVM=zeros(floor(NT*pp),1);
for i=1:NT*pp
 if PL(i,1)==Lsvm(i,1)
     accUSVM(i,1)=1;
 end
end

AccUSVM=mean(accUSVM)
%  
% 

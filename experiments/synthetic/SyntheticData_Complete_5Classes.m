clear; close all; clc;
NK=300;
NT=5*NK;
p=2;
dim=p;
UU=200;
pp=0.3;

L=zeros(NT,1);
L(1:NK,1)=ones(1,NK);
L(NK+1:2*NK,1)=2*ones(1,NK);
L(2*NK+1:3*NK,1)=3*ones(1,NK);
L(3*NK+1:4*NK,1)=4*ones(1,NK);
L(4*NK+1:5*NK,1)=5*ones(1,NK);

% radius1 = 0.1;
% radius2 = 0.5;
% radius3 = 1;
% radius4 = 2;
% radius5 = 4;
radius1 = 0.1;
radius2 = 0.1;
radius3 = 0.1;
radius4 = 0.1;
radius5 = 0.1;

r = 360*rand(NK,1);
circle1 = radius1.*[sin(r)+0.1*randn(NK,1),cos(r)+0.1*randn(NK,1)];
r = 360*rand(NK,1);
circle2 = radius2.*[sin(r)+0.1*randn(NK,1),cos(r)+0.1*randn(NK,1)];
r = 360*rand(NK,1);
circle3 = radius3.*[sin(r)+0.1*randn(NK,1),cos(r)+0.1*randn(NK,1)];
r = 360*rand(NK,1);
circle4 = radius4.*[sin(r)+0.1*randn(NK,1),cos(r)+0.1*randn(NK,1)];
r = 360*rand(NK,1);
circle5 = radius5.*[sin(r)+0.1*randn(NK,1),cos(r)+0.1*randn(NK,1)];


scatter(circle1(:,1),circle1(:,2),'.','r'); hold on;
scatter(circle2(:,1),circle2(:,2),'.','b'); hold on;
scatter(circle3(:,1),circle3(:,2),'.','g'); hold on;
scatter(circle4(:,1),circle4(:,2),'.','k'); hold on;
scatter(circle5(:,1),circle5(:,2),'.','m'); hold on;

axis square
hold on
 
 X1=circle1;X2=circle2; X3=circle3;X4=circle4; X5=circle5; 
 X=[X1;X2;X3;X4;X5];

%%
[sz1,a1]=size(L(L==1));
[sz2,a2]=size(L(L==2));
[sz3,a3]=size(L(L==3));
[sz4,a4]=size(L(L==4));
[sz5,a5]=size(L(L==5));
%%

sigma1=zeros(sz1,p^2);
sigma2=zeros(sz2,p^2);
sigma3=zeros(sz3,p^2);
sigma4=zeros(sz4,p^2);
sigma5=zeros(sz5,p^2);


df1=100000;
df2=100000;
df3=100000;
df4=100000;
df5=100000;

for i=1:sz1
    
S1=iwishrnd([0.001,0;0,0.001],df1)*(df1-p-1);
sigma1(i,:)=reshape(S1,1,p^2);

end

for i=1:sz2

S2=iwishrnd([0.001,0;0,0.001],df2)*(df2-p-1);
sigma2(i,:)=reshape(S2,1,p^2);

end

for i=1:sz3

S3=iwishrnd([0.001,0;0,0.001],df3)*(df3-p-1);
sigma3(i,:)=reshape(S3,1,p^2);

end
for i=1:sz4

S4=iwishrnd([0.001,0;0,0.001],df4)*(df4-p-1);
sigma4(i,:)=reshape(S4,1,p^2);

end
for i=1:sz5

S5=iwishrnd([0.001,0;0,0.001],df5)*(df5-p-1);
sigma5(i,:)=reshape(S5,1,p^2);

end


 sigma=[sigma1;sigma2;sigma3;sigma4;sigma5];

x1=cell(sz1,1);
x2=cell(sz2,1);
x3=cell(sz3,1);
x4=cell(sz4,1);
x5=cell(sz5,1);



for i=1:sz1
  
x1{i}=mvnrnd(X1(i,:),reshape(sigma1(i,:),2,2),UU);

end

for i=1:sz2

x2{i}=mvnrnd(X2(i,:),reshape(sigma2(i,:),2,2),UU);

end

for i=1:sz3

x3{i}=mvnrnd(X3(i,:),reshape(sigma3(i,:),2,2),UU);

end

for i=1:sz4

x4{i}=mvnrnd(X4(i,:),reshape(sigma4(i,:),2,2),UU);

end

for i=1:sz5

x5{i}=mvnrnd(X5(i,:),reshape(sigma5(i,:),2,2),UU);

end

x=[x1;x2;x3;x4;x5];

mx=zeros(NT,p);
for i=1:NT
    mx(i,:)=mean(x{i}(:,:));
end

K=zeros(NT,NT);
for i=1:NT
    for j=1:NT
K(i,j)=kernel2(mx(i,:),mx(j,:));
% K(i,j)=kernel2(X(i,:),X(j,:));
    end
end

Ud=cell(NT,1);
% Nd=zeros(NT,NT);

for i=1:NT
    aa=0;
    for j=1:NT
        [V,D]=eig(reshape(sigma(j,:),2,2));

%     aa=aa+kernel2diff(X(i,:),X(j,:))*V*(D.^0.5);
 aa=aa+kernel2diff(mx(i,:),mx(j,:))*V*(D.^0.5);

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


Ukpca=newy(:,1:2); % this is the correct version. Tested with certain PCA and generated correct chart.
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


for i=1:sz3
    
    
% scatter(mean(x1{i}(:,1)),mean(x1{i}(:,2)),'r');
hold 'on'
% Get the coordinates of the data mean

%covariance= reshape(sigma1(i,:),2,2);

covariance=cov(x3{i});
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




avg =mean(x3{i}(:,:));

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
plot(r_ellipse(:,1) + X0,r_ellipse(:,2) + Y0,'-','Color', 'g')
hold on;


%%%%
% text(avg(:,1),avg(:,2), uij(i,:))
end

hold on

for i=1:sz4
    
    
% scatter(mean(x1{i}(:,1)),mean(x1{i}(:,2)),'r');
hold 'on'
% Get the coordinates of the data mean

%covariance= reshape(sigma1(i,:),2,2);

covariance=cov(x4{i});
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




avg =mean(x4{i}(:,:));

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
plot(r_ellipse(:,1) + X0,r_ellipse(:,2) + Y0,'-','Color', 'k')
hold on;


%%%%
% text(avg(:,1),avg(:,2), uij(i,:))
end

hold on

for i=1:sz5
    
    
% scatter(mean(x1{i}(:,1)),mean(x1{i}(:,2)),'r');
hold 'on'
% Get the coordinates of the data mean

%covariance= reshape(sigma1(i,:),2,2);

covariance=cov(x5{i});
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




avg =mean(x5{i}(:,:));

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
plot(r_ellipse(:,1) + X0,r_ellipse(:,2) + Y0,'-','Color', 'm')
hold on;


%%%%
% text(avg(:,1),avg(:,2), uij(i,:))
end

hold on

%% eigenvector graphs
% quiver(X(1,1),X(1,2),V(1,2),V(2,2),'b') % in matlab, the eigen vectors are not sorted. 
% %so here the 2nd eigenvector corresponds to the largest eigen value. Try D
% %and UD in the command window to check the eigenvalues
% quiver(X(1,1),X(1,2),kV(1,2),kV(2,2),'r')
%%
figure
scatter(Cpca(1:sz1,1),Cpca(1:sz1,2),'r','.')
hold on
scatter(Cpca(sz1+1:sz1+sz2,1),Cpca(sz1+1:sz1+sz2,2),'b','.')
hold on
scatter(Cpca(sz1+sz2+1:sz1+sz2+sz3,1),Cpca(sz1+sz2+1:sz1+sz2+sz3,2),'g','.')
hold on
scatter(Cpca(sz1+sz2+sz3+1:sz1+sz2+sz3+sz4,1),Cpca(sz1+sz2+sz3+1:sz1+sz2+sz3+sz4,2),'k','.')
hold on
scatter(Cpca(sz1+sz2+sz3+sz4+1:sz1+sz2+sz3+sz4+sz5,1),Cpca(sz1+sz2+sz3+sz4+1:sz1+sz2+sz3+sz4+sz5,2),'m','.')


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
scatter(Ukpca(sz1+sz2+1:sz1+sz2+sz3,1),Ukpca(sz1+sz2+1:sz1+sz2+sz3,2),'g','.')
hold on
scatter(Ukpca(sz1+sz2+sz3+1:sz1+sz2+sz3+sz4,1),Ukpca(sz1+sz2+sz3+1:sz1+sz2+sz3+sz4,2),'k','.')
hold on
scatter(Ukpca(sz1+sz2+sz3+sz4+1:sz1+sz2+sz3+sz4+sz5,1),Ukpca(sz1+sz2+sz3+sz4+1:sz1+sz2+sz3+sz4+sz5,2),'m','.')
title('uncertain kpca')


%% UKPCA+DT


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
k=1;

%% k-fold cross-validation

hpartition = cvpartition(NT,'Holdout',pp); % Nonstratified partition
idxTrain = training(hpartition);
tblTrain = x(idxTrain,:);
idxNew = test(hpartition);
tblNew = x(idxNew,:);


%%

for i=1:NT*(pp)
    for j=1:NT*(1-pp)
%         D(i,j)=(0.25*(mx(tblNew(i,:)))-mx(tblTrain(j,:)))/(cov(x{i}(:,:))+(cov(x{j}(:,:))))*(mx(i,:)-mx(j,:))'+(0.125*log((det(0.5*((cov(x{j}(:,:))+(cov(x{i}(:,:))))))/(((det(cov(x{j}(:,:)))*det(cov(x{i}(:,:)))).^0.5))))));
          D(i,j)=(0.25*(mean(tblNew{i})-mean(tblTrain{j}))/(cov(tblNew{i}(:,:))+(cov(tblTrain{j}(:,:))))*(mean(tblNew{i})-mean(tblTrain{j}))'+(0.125*log((det(0.5*((cov(tblNew{i}(:,:))+(cov(tblTrain{j}(:,:))))))/(((det(cov(tblNew{i}(:,:)))*det(cov(tblTrain{j}(:,:)))).^0.5))))));

    end
end
PL=zeros(NT*pp,1);
accknn=zeros(NT*pp,1);
for i=1:NT*pp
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
H1=[0.01 0.01];
H2=[0.1 0.1];
H3=[0.1 0.1];
H4=[0.1 0.1];
H5=[0.1 0.1];

LTrain=L(idxTrain,1);
LTest=L(idxNew,1);

[ssz1,mm]=size(LTrain(LTrain==1));
[ssz2,mm]=size(LTrain(LTrain==2));
[ssz3,mm]=size(LTrain(LTrain==3));
[ssz4,mm]=size(LTrain(LTrain==4));
[ssz5,mm]=size(LTrain(LTrain==5));

TrainC1=cell(ssz1,1); covTrainC1=cell(ssz1,1);
TrainC2=cell(ssz2,1); covTrainC2=cell(ssz2,1);
TrainC3=cell(ssz3,1); covTrainC3=cell(ssz3,1);
TrainC4=cell(ssz4,1); covTrainC4=cell(ssz4,1);
TrainC5=cell(ssz5,1); covTrainC5=cell(ssz5,1);


j=0;
    k=0;
    n=0;
m=0;
h=0;

for i=1:NT*(1-pp) 

   if LTrain(i,1)==1
       j=j+1;
       TrainC1{j}=tblTrain{i};
       covTrainC1{j}=cov(TrainC1{j});
   elseif LTrain(i,1)==2
       k=k+1;
       TrainC2{k}=tblTrain{i};
       covTrainC2{k}=cov(TrainC2{k});
   elseif LTrain(i,1)==3
              n=n+1;
       TrainC3{n}=tblTrain{i};
       covTrainC3{n}=cov(TrainC3{n});
   elseif LTrain(i,1)==4
              m=m+1;
       TrainC4{n}=tblTrain{i};
       covTrainC4{n}=cov(TrainC4{n});
   else 
              h=h+1;
       TrainC5{n}=tblTrain{i};
       covTrainC5{n}=cov(TrainC5{n});
   end
end

% covTC1=mean(cell2mat(covTrainC1));
% covTC2=mean(cell2mat(covTrainC2));
% covTC3=mean(cell2mat(covTrainC3));

covTC1={mean(cat(3,covTrainC1{:}),3)};
covTC2={mean(cat(3,covTrainC2{:}),3)};
covTC3={mean(cat(3,covTrainC3{:}),3)};
covTC4={mean(cat(3,covTrainC4{:}),3)};
covTC5={mean(cat(3,covTrainC5{:}),3)};



PB=zeros(NT*pp,2);
 for i=1:(NT*pp)
    PB(i,1)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC1)),covTC1{:},H1);
    PB(i,2)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC2)),covTC2{:},H2);
    PB(i,3)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC3)),covTC3{:},H3);
    PB(i,4)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC4)),covTC4{:},H4);
    PB(i,5)=conditionalPROB(mean(tblNew{i}),diag(cov(tblNew{i}))',mean(cell2mat(TrainC5)),covTC5{:},H5);

 end

 Lnew=zeros(NT*pp,1);
for i=1:NT*pp
    if PB(i,1)==max(PB(i,:))
        Lnew(i,1)=1;
    elseif PB(i,2)==max(PB(i,:))
        Lnew(i,1)=2;
    elseif PB(i,3)==max(PB(i,:))
        Lnew(i,1)=3;
    elseif PB(i,4)==max(PB(i,:))
        Lnew(i,1)=4;
    elseif PB(i,5)==max(PB(i,:))
        Lnew(i,1)=5;
    end
end
    accUNB=zeros(NT*pp,1);
for i=1:NT*pp
 if PL(i,1)==Lnew(i,1)
     accUNB(i,1)=1;
 end
end

AccUNB=mean(accUNB)


%% uncertain SVM

uncertainty=0.5*ones(NT,2);
lambda=1;

L1=(L==1); %L1(L1==0)= -1;
L2=(L==2); %L2(L2==0)= -1;
L3=(L==3); %L2(L2==0)= -1;
L4=(L==4); %L2(L2==0)= -1;
L5=(L==5); %L2(L2==0)= -1;


%     
 [w1, b1]=svm_gsu(X,L1,uncertainty,lambda); 
 [w2, b2]=svm_gsu(X,L2,uncertainty,lambda); 
 [w3, b3]=svm_gsu(X,L3,uncertainty,lambda); 
 [w4, b4]=svm_gsu(X,L4,uncertainty,lambda); 
 [w5, b5]=svm_gsu(X,L5,uncertainty,lambda); 

 
 Lsvm=zeros(NT,1);
 for i=1:NT
     if w1'*X(i,:)'>=0
         Lsvm(i,1)=1;
     elseif w2'*X(i,:)'>=0
         Lsvm(i,1)=2;
     elseif w3'*X(i,:)'>=0
         Lsvm(i,1)=3;
     elseif w4'*X(i,:)'>=0
         Lsvm(i,1)=4;    
     elseif w5'*X(i,:)'>=0
         Lsvm(i,1)=5;
     end
 end
         
     accUSVM=zeros(NT*pp,1);
for i=1:NT*pp
 if PL(i,1)==Lsvm(i,1)
     accUSVM(i,1)=1;
 end
end

AccUSVM=mean(accUSVM)
%  
% 

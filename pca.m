function [pcs,v,d,sigma] = pca(fname,nrows,ncols,nvars,varargin)

% [pcs,v,d,sigma] = pca(fname,nrows,ncols,nvars,varargin)
%
% PCA - principal component analysis
%
% Input
% fname - file name of multivariate band sequential (BSQ) byte input image
% nrows - number of rows in input
% ncols - number of columns in input
% nvars - number of variables or bands or channels in input
% flag  - 0, 1 or 2
%
% flag = 0 - eigenvectors scaled as from eig
% flag = 1 - PCs will be standardised to unit variance
% flag = 2 - eigenvectors will be unit vectors (default)
%
% Output
% pcs    - the factors stored in an ncols by nrows by nvars array
%          (each factor is transposed, see below)
% v      - the eigenvectors or weights to obtain the factors from the
%          original variables
% d      - the eigenvalues
% sigma  - variance-covariance matrix of input image
%
% output array consists of transposed images
% must be viewed with e.g. imshow(reshape(pcs(:,:,1),ncols,nrows)',[-30 30])

% (c) Copyright 2005
% Allan Aasbjerg Nielsen
% aa@imm.dtu.dk, www.imm.dtu.dk/~aa
% 6 Feb 2005

if ~ischar(fname), error('fname should be a char string'); end
if nargin<4, error('Not enough input arguments.'); end
if nargin>5, error('Too many input arguments.'); end

flag = 2;
if nargin==5
    flag = varargin{end};
end

fid = fopen(fname,'r');
[x,count] = fread(fid,'uint8');
fclose(fid);
if count~=(nrows*ncols*nvars)
    error('data in fname do not match nrows, ncols, nvars');
end

X = reshape(x,nrows*ncols,nvars);
sigma = cov(X);

[v1,d1] = eig(sigma);
d2 = diag(d1);
[dum,idx] = sort(d2);
d = fliplr(d2(idx)'); % largest eigenvalue first
v = fliplr(v1(:,idx));

% sum of correlations between X and PCs positive
invstderr = diag(1./std(X));
invstderrpc = diag(1./sqrt(diag(v'*sigma*v)));
sgn = diag(sign(sum(invstderr*sigma*v*invstderrpc)));
v = v*sgn;

N = nrows*ncols;
X = X-repmat(mean(X),N,1);
if flag==0
    pcs = X*v;
elseif flag==1 % unit variance
    % scale v to give PCs with unit variance
    aux1 = v'*sigma*v; % dispersion of PCs
    aux2 = 1./sqrt(diag(aux1));
    aux3 = repmat(aux2',nvars,1);
    v = v.*aux3; % now dispersion is unit matrix
    %v'*sigma*v
    pcs = X*v;
elseif flag==2 % v unit vector
    aux1 = v'*v;
    aux2 = 1./sqrt(diag(aux1));
    aux3 = repmat(aux2',nvars,1);
    v = v.*aux3; % now v contains unit vectors in columns
    %v'*v
    pcs = X*v;
end
%cov(pcs)

% output array pcs consists of transposed images
pcs = reshape(pcs,ncols,nrows,nvars);
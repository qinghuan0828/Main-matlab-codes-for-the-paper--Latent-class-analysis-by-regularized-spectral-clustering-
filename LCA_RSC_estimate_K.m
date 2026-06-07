function Kq = LCA_RSC_estimate_K(R, Kmax)
% LCA_RSC_estimate_K  Estimate number of latent classes via modularity.
%   Input:
%       R     - N x J response matrix (0..M)
%       Kmax  - maximum candidate number (default: min(N,J) but user 
%               can set 10 or 15)
%   Output:
%       Kq    - estimated K

    if nargin < 2
        Kmax = min(size(R,1), size(R,2));   % fallback, but typically set to 10 or 15
    end
    [N,J] = size(R);
    M = max(R(:));
    tau = M * max(N,J);
    D = diag(sum(R,2)) + tau * eye(N);
    for i = 1:N
        D(i,i) = 1 / sqrt(D(i,i));
    end
    L = D * R;
    Q = zeros(Kmax, 1);
    for k = 1:Kmax
        [U, ~, ~] = svds(L, k);
        label = kmeans(U, k, 'Replicates', 100);
        Q(k) = modularity(R*R', label);
    end
    [~, idx] = max(Q);
    Kq = idx(1);
end
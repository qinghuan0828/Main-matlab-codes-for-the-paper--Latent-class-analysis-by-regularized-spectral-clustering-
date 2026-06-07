function Kq = LCA_RSCn_estimate_K(R, Kmax)
% LCA_RSCn_estimate_K  Estimate K using LCA-RSCn.
%   Input: same as LCA_RSC_estimate_K

    if nargin < 2
        Kmax = min(size(R,1), size(R,2));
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
        label = kmeans(normr(U), k, 'Replicates', 100);
        Q(k) = modularity(R*R', label);
    end
    [~, idx] = max(Q);
    Kq = idx(1);
end
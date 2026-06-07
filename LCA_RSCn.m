function [Zhat, Thetahat] = LCA_RSCn(R, K)
% LCA_RSCn  Same as LCA_RSC but with row-normalised left singular vectors.
%   Input/Output: same as LCA_RSC.

    [N,J] = size(R);
    M = max(R(:));
    tau = M * max(N,J);
    D = diag(sum(R,2)) + tau * eye(N);
    for i = 1:N
        D(i,i) = 1 / sqrt(D(i,i));
    end
    L = D * R;
    [U, ~, ~] = svds(L, K);
    label = kmeans(normr(U), K, 'Replicates', 100);
    Zhat = zeros(N, K);
    for i = 1:N
        Zhat(i, label(i)) = 1;
    end
    Thetahat = R' * Zhat / (Zhat' * Zhat);
    Thetahat = max(0, min(Thetahat, M));
end
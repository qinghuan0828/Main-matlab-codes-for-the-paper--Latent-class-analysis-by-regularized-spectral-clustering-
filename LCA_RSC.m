function [Zhat, Thetahat] = LCA_RSC(R, K)
% LCA_RSC  Latent class analysis by regularized spectral clustering.
%   Input:
%       R        - N x J observed response matrix (entries 0..M)
%       K        - number of latent classes
%   Output:
%       Zhat     - N x K binary classification matrix
%       Thetahat - J x K estimated item parameter matrix (clipped to [0,M])

    [N,J] = size(R);
    M = max(R(:));
    tau = M * max(N,J);
    D = diag(sum(R,2)) + tau * eye(N);
    for i = 1:N
        D(i,i) = 1 / sqrt(D(i,i));
    end
    L = D * R;
    [U, ~, ~] = svds(L, K);
    label = kmeans(U, K, 'Replicates', 100);
    Zhat = zeros(N, K);
    for i = 1:N
        Zhat(i, label(i)) = 1;
    end
    Thetahat = R' * Zhat / (Zhat' * Zhat);
    Thetahat = max(0, min(Thetahat, M));
end
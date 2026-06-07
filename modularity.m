function Q = modularity(A, label)
% MODULARITY  Newman-Girvan modularity for weighted adjacency matrix.
%   Input:
%       A      - N x N symmetric matrix
%       label  - N x 1 vector of class labels
%   Output:
%       Q      - modularity value (higher = better partition)

    n = size(A,1);
    K = max(label);                     % number of latent classes
    S = zeros(n, K);
    for i = 1:n
        S(i, label(i)) = 1;
    end
    m = sum(A(:))/2;
    d = sum(A,2);
    B = A - (d * d') / (2*m);
    Q = (1/(2*m)) * trace(S' * B * S);
end
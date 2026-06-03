function D2 = mspace_dist2(A, B)
    % Efficient calculation of squared pairwise distances between matrix rows
    % Formula: ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a*b'
    AA = sum(A.^2, 2);
    BB = sum(B.^2, 2);
    AB = A * B';
    D2 = abs(repmat(AA, 1, size(B, 1)) + repmat(BB', size(A, 1), 1) - 2 * AB);
end

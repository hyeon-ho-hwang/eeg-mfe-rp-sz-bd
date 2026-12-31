function fe = fuzzy_entropy_chebyshev(y, m, tol, nExp, centerTemplates)
% FUZZY_ENTROPY_CHEBYSHEV Compare equal-length template pairs at delay one.
    if nargin < 5, centerTemplates = false; end
    validateattributes(centerTemplates, {'logical'}, {'scalar'});
    validateattributes(y, {'numeric'}, {'real','vector','finite','nonempty'});
    validateattributes(m, {'numeric'}, {'scalar','integer','positive','finite'});
    validateattributes(tol, {'numeric'}, {'scalar','real','positive','finite'});
    validateattributes(nExp, {'numeric'}, {'scalar','real','positive','finite'});
    y = double(y(:));
    N = numel(y) - m;
    if N < 2
        error('Each scale must contain at least two templates of length m + 1.');
    end
    X = y((1:N).' + (0:m));
    if centerTemplates
        % The optional variant subtracts a different mean for each dimension.
        Xm = X(:,1:m) - mean(X(:,1:m),2);
        X = X - mean(X,2);
    else
        Xm = X(:,1:m);
    end
    logM = -Inf;
    logM1 = -Inf;
    % Both dimensions use the same unordered pairs. The count cancels in the ratio.
    for first = 1:256:N-1
        a = first:min(first+255,N-1);
        for start = first:256:N
            b = start:min(start+255,N);
            dist = zeros(numel(a),numel(b));
            for j = 1:m
                dist = max(dist, abs(Xm(a,j) - Xm(b,j).'));
            end
            if first == start
                dist(a.' >= b) = Inf;
            end
            logM = accumulate(logM, -log(2) * (dist(:) / tol).^nExp);
            if centerTemplates
                dist(:) = 0;
                for j = 1:m
                    dist = max(dist, abs(X(a,j) - X(b,j).'));
                end
                if first == start
                    dist(a.' >= b) = Inf;
                end
            end
            dist = max(dist, abs(X(a,m+1) - X(b,m+1).'));
            logM1 = accumulate(logM1, -log(2) * (dist(:) / tol).^nExp);
        end
    end
    fe = logM - logM1;
    if ~isfinite(fe)
        error('Nonfinite fuzzy entropy. Check signal units and tolerance.');
    end
end

function total = accumulate(previous, values)
    peak = max(max(values),previous);
    if isfinite(peak)
        total = peak + log(exp(previous-peak) + sum(exp(values-peak)));
    else
        total = previous;
    end
end

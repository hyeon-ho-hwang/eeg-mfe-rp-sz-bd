function out = compute_regional_relative_power(eegData, chanLabels, fs)
% COMPUTE_REGIONAL_RELATIVE_POWER Compute regional FFT relative power.
%   Computes square-root-transformed relative power across theta, alpha, beta,
%   and gamma bands (normalized to 4-50 Hz) using Hann-windowed overlapping 2-s
%   segments (500-ms step).

    if nargin < 3 || isempty(fs)
        fs = 1000;
    end
    if ~isnumeric(fs) || ~isscalar(fs) || ~isreal(fs) || ~isfinite(fs) || fs < 100 || mod(fs,2) ~= 0
        error('Sampling rate fs must be an even integer >= 100 Hz to resolve up to 50 Hz.');
    end
    validateattributes(eegData, {'numeric'}, {'2d','nonempty','real','finite'});
    if size(eegData, 1) ~= numel(chanLabels)
        error('Row count of eegData (%d) must match numel(chanLabels) (%d).', ...
            size(eegData, 1), numel(chanLabels));
    end

    winSamples  = round(2.0 * fs);
    stepSamples = max(1, round(0.5 * fs));
    nSamples    = size(eegData, 2);
    if nSamples < winSamples
        error('Signal duration (%d samples) is shorter than one 2-s window (%d samples).', ...
            nSamples, winSamples);
    end

    starts  = 1:stepSamples:(nSamples - winSamples + 1);
    nEpochs = numel(starts);

    regions = struct( ...
        'LeftFrontal',  {{'AF3','F1','F3','F5'}}, ...
        'RightFrontal', {{'AF4','F2','F4','F6'}}, ...
        'LeftCentral',  {{'FC1','FC3','FC5','C1','C3','C5','CP1','CP3','CP5'}}, ...
        'RightCentral', {{'FC2','FC4','FC6','C2','C4','C6','CP2','CP4','CP6'}}, ...
        'LeftParietal', {{'P1','P3','P5','PO3','PO5'}}, ...
        'RightParietal',{{'P2','P4','P6','PO4','PO6'}});
    regNames = fieldnames(regions);

    bands = struct('theta', [4, 8], 'alpha', [8, 12], 'beta', [12, 30], 'gamma', [30, 50]);
    bandNames = {'theta', 'alpha', 'beta', 'gamma'};

    labelsStr = upper(strtrim(string(chanLabels(:))));
    if any(ismissing(labelsStr) | labelsStr == "") || numel(unique(labelsStr)) ~= numel(labelsStr)
        error('Channel labels must be nonempty and unique.');
    end
    regIdx    = struct();
    for rIdx = 1:numel(regNames)
        rn = regNames{rIdx};
        [~, loc] = ismember(upper(string(regions.(rn))), labelsStr);
        if any(loc == 0)
            error('Incomplete electrode set for region %s.', rn);
        end
        regIdx.(rn) = loc;
    end
    indices = struct2cell(regIdx);
    uniqueChIdx = unique([indices{:}]);

    % Periodic Hann taper and Welch normalization factor without requiring Signal Processing Toolbox.
    winVec   = 0.5 * (1 - cos(2 * pi * (0:(winSamples - 1)) / winSamples));
    winNorm  = fs * sum(winVec .^ 2);
    nOneSide = floor(winSamples / 2) + 1;
    freqs    = (0:(nOneSide - 1)) * (fs / winSamples);
    totalMask = (freqs >= 4) & (freqs <= 50);

    nChan    = size(eegData, 1);
    chBandRP = nan(nChan, numel(bandNames));

    for c = 1:numel(uniqueChIdx)
        ch = uniqueChIdx(c);
        psdAccum = zeros(1, nOneSide);
        for ep = 1:nEpochs
            seg = double(eegData(ch, starts(ep):(starts(ep) + winSamples - 1)));
            seg = (seg - mean(seg)) .* winVec;
            X = fft(seg);
            P = abs(X(1:nOneSide)).^2 / winNorm;
            if nOneSide > 2
                if mod(winSamples, 2) == 0
                    P(2:(end - 1)) = 2 * P(2:(end - 1));
                else
                    P(2:end) = 2 * P(2:end);
                end
            end
            psdAccum = psdAccum + P;
        end
        psdMean = psdAccum / nEpochs;
        totalPower = trapz(freqs(totalMask), psdMean(totalMask));
        if ~isfinite(totalPower) || totalPower <= 0
            error('A required electrode has no finite positive power in the analysis band.');
        end

        for bIdx = 1:numel(bandNames)
            br = bands.(bandNames{bIdx});
            bMask = (freqs >= br(1)) & (freqs <= br(2));
            chBandRP(ch, bIdx) = trapz(freqs(bMask), psdMean(bMask)) / totalPower;
        end
    end

    nFeat        = numel(regNames) * numel(bandNames);
    featureNames = strings(1, nFeat);
    featureVals  = nan(1, nFeat);

    col = 1;
    for rIdx = 1:numel(regNames)
        rn = regNames{rIdx};
        for bIdx = 1:numel(bandNames)
            bn = bandNames{bIdx};
            featureNames(col) = sprintf('%s_%s_RP', rn, bn);
            rawVal = mean(chBandRP(regIdx.(rn), bIdx));
            featureVals(col) = sqrt(rawVal);
            col = col + 1;
        end
    end

    out = struct();
    out.featureNames = featureNames;
    out.values       = featureVals;
    out.nEpochs      = nEpochs;
end

function out = compute_band_scale_mfe(eegData, chanLabels, cfg)
% COMPUTE_BAND_SCALE_MFE Compute regional band-scale multiscale fuzzy entropy.
%   Returns 24 regional band-scale MFE features (6 scalp regions x 4 frequency-
%   mapped scale bands; Hwang et al., 2025) from a 30-s EEG segment (1000 Hz)
%   using a fixed tolerance relative to the original signal standard deviation.

    if nargin < 3 || isempty(cfg)
        cfg = struct();
    end
    if ~isfield(cfg, 'centerTemplates'), cfg.centerTemplates = false; end
    validateattributes(cfg.centerTemplates, {'logical'}, {'scalar'});
    if ~isfield(cfg, 'm'),        cfg.m = 2; end
    if ~isfield(cfg, 'r'),        cfg.r = 0.15; end
    if ~isfield(cfg, 'n'),        cfg.n = 2; end
    if ~isfield(cfg, 'maxScale'), cfg.maxScale = 70; end
    validateattributes(cfg.maxScale, {'numeric'}, {'scalar','integer','>=',70,'finite'});
    validateattributes(cfg.m, {'numeric'}, {'scalar','integer','positive','finite'});
    if ~isfield(cfg, 'scales'),   cfg.scales = 1:cfg.maxScale; end

    validateattributes(eegData, {'numeric'}, {'2d','nonempty','real','finite'});
    if size(eegData, 1) ~= numel(chanLabels)
        error('Row count of eegData (%d) must match numel(chanLabels) (%d).', ...
            size(eegData, 1), numel(chanLabels));
    end

    bandScales = struct('theta', 41:70, 'alpha', 30:40, 'beta', 13:29, 'gamma', 7:12);
    regions = struct( ...
        'LeftFrontal',  {{'AF3','F1','F3','F5'}}, ...
        'RightFrontal', {{'AF4','F2','F4','F6'}}, ...
        'LeftCentral',  {{'FC1','FC3','FC5','C1','C3','C5','CP1','CP3','CP5'}}, ...
        'RightCentral', {{'FC2','FC4','FC6','C2','C4','C6','CP2','CP4','CP6'}}, ...
        'LeftParietal', {{'P1','P3','P5','PO3','PO5'}}, ...
        'RightParietal',{{'P2','P4','P6','PO4','PO6'}});
    regNames  = fieldnames(regions);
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
    validateattributes(cfg.scales, {'numeric'}, {'vector','integer','positive','<=',cfg.maxScale});
    evalScales = unique(cfg.scales);
    if ~all(ismember(7:70,evalScales)) || floor(size(eegData,2)/max(evalScales)) < cfg.m+2
        error('All scales 7 through 70 and sufficient samples per scale are required.');
    end

    chCurves = nan(size(eegData, 1), cfg.maxScale);
    for c = 1:numel(uniqueChIdx)
        ch  = uniqueChIdx(c);
        sig = double(eegData(ch, :));
        sdOrig = std(sig, 0);
        if ~isfinite(sdOrig) || sdOrig == 0
            error('Invalid signal variance in a required channel.');
        end
        sig = (sig - mean(sig)) / sdOrig;

        % Fixed tolerance relative to the unit-SD original signal across all scales (Costa et al., 2005).
        for tau = evalScales(:).'
            nBlocks = floor(numel(sig) / tau);
            cg = mean(reshape(sig(1:(nBlocks * tau)), tau, nBlocks), 1);
            chCurves(ch, tau) = fuzzy_entropy_chebyshev(cg, cfg.m, cfg.r, cfg.n, cfg.centerTemplates);
        end
    end

    nFeat        = numel(regNames) * numel(bandNames);
    featureNames = strings(1, nFeat);
    featureVals  = nan(1, nFeat);
    regionCurves = nan(numel(regNames), cfg.maxScale);

    col = 1;
    for rIdx = 1:numel(regNames)
        rn = regNames{rIdx};
        regCurve = mean(chCurves(regIdx.(rn), :), 1);
        regionCurves(rIdx, :) = regCurve;

        for bIdx = 1:numel(bandNames)
            bn = bandNames{bIdx};
            featureNames(col) = sprintf('%s_%s_FuzzyEn', rn, bn);
            featureVals(col)  = mean(regCurve(bandScales.(bn)));
            col = col + 1;
        end
    end

    out = struct();
    out.config = cfg;
    out.featureNames = featureNames;
    out.values       = featureVals;
    out.regionNames  = string(regNames).';
    out.regionCurves = regionCurves;
    out.scales       = 1:cfg.maxScale;
    out.evaluatedScales = evalScales;
end

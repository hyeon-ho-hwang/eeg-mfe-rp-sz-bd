function results = simulate_mfe_frequency_mapping(cfg)
% SIMULATE_MFE_FREQUENCY_MAPPING Sinusoidal scale-to-frequency mapping simulation.
%   Evaluates multiscale fuzzy entropy (Costa et al., 2005; Chen et al., 2007;
%   Hwang et al., 2025) on noisy sinusoidal carriers at 8, 12, 30, and 50 Hz
%   using a fixed tolerance relative to the original signal standard deviation.

    if nargin < 1 || isempty(cfg)
        cfg = struct();
    end
    if ~isfield(cfg, 'fs'),         cfg.fs = 1000; end
    if ~isfield(cfg, 'durationS'),  cfg.durationS = 30; end
    if ~isfield(cfg, 'freqsHz'),    cfg.freqsHz = [8, 12, 30, 50]; end
    if ~isfield(cfg, 'nRepeats'),   cfg.nRepeats = 1000; end
    if ~isfield(cfg, 'noiseSD'),    cfg.noiseSD = 0.10; end
    if ~isfield(cfg, 'centerTemplates'), cfg.centerTemplates = false; end
    validateattributes(cfg.centerTemplates, {'logical'}, {'scalar'});
    if ~isfield(cfg, 'm'),          cfg.m = 2; end
    if ~isfield(cfg, 'r'),          cfg.r = 0.15; end
    if ~isfield(cfg, 'n'),          cfg.n = 2; end
    if ~isfield(cfg, 'maxScale'),   cfg.maxScale = 500; end
    if ~isfield(cfg, 'seed'),       cfg.seed = 42; end

    validateattributes(cfg.fs, {'numeric'}, {'real','positive','finite','scalar'});
    validateattributes(cfg.durationS, {'numeric'}, {'real','positive','finite','scalar'});
    validateattributes(cfg.freqsHz, {'numeric'}, {'vector','nonempty','real','positive','<',cfg.fs/2});
    validateattributes(cfg.nRepeats, {'numeric'}, {'integer','positive','finite','scalar'});
    validateattributes(cfg.maxScale, {'numeric'}, {'integer','>=',3,'finite','scalar'});
    validateattributes(cfg.noiseSD, {'numeric'}, {'real','nonnegative','finite','scalar'});
    validateattributes(cfg.m, {'numeric'}, {'integer','positive','finite','scalar'});
    if floor(round(cfg.fs * cfg.durationS)/cfg.maxScale) < cfg.m+2
        error('Insufficient samples at the largest requested scale.');
    end
    stream = RandStream('mt19937ar','Seed',cfg.seed);

    nSamples   = round(cfg.fs * cfg.durationS);
    t          = (0:(nSamples - 1)) / cfg.fs;
    nFreqs     = numel(cfg.freqsHz);
    meanCurves = nan(nFreqs, cfg.maxScale);
    sdCurves   = nan(nFreqs, cfg.maxScale);
    peakScale  = nan(nFreqs, 1);

    for fIdx = 1:nFreqs
        fHz    = cfg.freqsHz(fIdx);
        curves = nan(cfg.nRepeats, cfg.maxScale);

        for rep = 1:cfg.nRepeats
            sig = sin(2 * pi * fHz * t) + cfg.noiseSD * randn(stream, 1, nSamples);
            sdOrig = std(sig, 0);
            if ~isfinite(sdOrig) || sdOrig == 0
                error('Invalid variance of the simulated signal.');
            end
            sig = (sig - mean(sig)) / sdOrig;

            % Fixed tolerance relative to the unit-SD original signal across all scales (Costa et al., 2005).
            for tau = 1:cfg.maxScale
                cg = coarse_grain(sig, tau);
                curves(rep, tau) = fuzzy_entropy_chebyshev(cg, cfg.m, cfg.r, cfg.n, cfg.centerTemplates);
            end
        end

        meanCurves(fIdx, :) = mean(curves, 1, 'omitnan');
        sdCurves(fIdx, :)   = std(curves, 0, 1, 'omitnan');
        curve = meanCurves(fIdx,:);
        peak = find(curve(2:end-1) > curve(1:end-2) & curve(2:end-1) >= curve(3:end),1);
        if ~isempty(peak)
            peakScale(fIdx) = peak + 1;
        end
        fprintf('Frequency %g Hz, first interior peak at scale %g\n', fHz, peakScale(fIdx));
    end

    results = struct();
    results.freqsHz    = cfg.freqsHz;
    results.scales     = 1:cfg.maxScale;
    results.meanCurves = meanCurves;
    results.sdCurves   = sdCurves;
    results.peakScale  = peakScale;
    results.config     = cfg;
end

function y = coarse_grain(x, tau)
    nBlocks = floor(numel(x) / tau);
    y = mean(reshape(x(1:(nBlocks * tau)), tau, nBlocks), 1);
end

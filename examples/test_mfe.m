function test_mfe()
% TEST_MFE Compare the pair-count implementation with the explicit formula.
    old = rng(123,'twister');
    restore = onCleanup(@() rng(old));
    for n = [7 259 515]
        x = randn(n,1);
        idx = (1:n-2).' + (0:2);
        A = x(idx);
        D = max(abs(A(:,1)-A(:,1).'),abs(A(:,2)-A(:,2).'));
        D(1:n-1:end) = inf;
        w = sum(exp(-log(2)*(D/0.15).^2),'all');
        D = max(D,abs(A(:,3)-A(:,3).'));
        v = sum(exp(-log(2)*(D/0.15).^2),'all');
        assert(abs(fuzzy_entropy_chebyshev(x,2,0.15,2)+log(v/w))<1e-10);
        for m = 2:3
            B = A(:,1:m) - mean(A(:,1:m),2);
            D = zeros(n-2);
            for j = 1:m
                D = max(D,abs(B(:,j)-B(:,j).'));
            end
            D(1:n-1:end) = inf;
            if m==2
                w = sum(exp(-log(2)*(D/0.15).^2),'all');
            else
                v = sum(exp(-log(2)*(D/0.15).^2),'all');
            end
        end
        assert(abs(fuzzy_entropy_chebyshev(x,2,0.15,2,true)+log(v/w))<1e-10);
    end
    labels = split("AF3 F1 F3 F5 AF4 F2 F4 F6 FC1 FC3 FC5 C1 C3 C5 CP1 CP3 CP5 FC2 FC4 FC6 C2 C4 C6 CP2 CP4 CP6 P1 P3 P5 PO3 PO5 P2 P4 P6 PO4 PO6");
    signal = repmat(sin(2*pi*10*(0:29999)/1000),numel(labels),1);
    rp = compute_regional_relative_power(signal,labels,1000);
    assert(rp.nEpochs==57 && all(abs(rp.values(2:4:end)-1)<1e-12));
    assert(all(abs(sum(reshape(rp.values.^2,4,[]),1)-1)<1e-12));
    features = compute_band_scale_mfe(randn(numel(labels),700),labels,struct('scales',7:70));
    assert(numel(features.values)==24 && all(isfinite(features.values)));
    for flag = 1:3
        failed = false;
        try
            if flag==1
                compute_regional_relative_power(signal(2:end,:),labels(2:end));
            elseif flag==2
                compute_band_scale_mfe(signal,labels,struct('scales',7:68));
            else
                compute_regional_relative_power(signal*0,labels);
            end
        catch
            failed = true;
        end
        assert(failed);
    end
    cfg = struct('durationS',0.8,'maxScale',70,'nRepeats',2);
    a = simulate_mfe_frequency_mapping(cfg);
    b = simulate_mfe_frequency_mapping(cfg);
    assert(isequaln(a,b) && all(isfinite(a.meanCurves),'all'));
    disp('MFE reference, feature, relative power, invalid-input and reproducibility checks passed.')
end

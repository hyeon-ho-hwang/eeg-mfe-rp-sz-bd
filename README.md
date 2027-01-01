# Multiscale Fuzzy Entropy and Relative Power EEG Biomarkers for Differentiating Schizophrenia and Bipolar Disorder

Research implementation of selected methods from the following article.

> **Hwang, H.-H.**, Choi, K.-M., Kim, S., & Lee, S.-H. (2025). Machine learning-based differentiation of schizophrenia and bipolar disorder using multiscale fuzzy entropy and relative power from resting-state EEG. *Translational Psychiatry*, 15(1), 144. [https://doi.org/10.1038/s41398-025-03354-y](https://doi.org/10.1038/s41398-025-03354-y)

*(For the preceding multiscale sample entropy study across schizophrenia and bipolar disorder subtypes, see Hwang, H.-H., et al., 2024, Progress in Neuro-Psychopharmacology and Biological Psychiatry, 134, 111048, [https://doi.org/10.1016/j.pnpbp.2024.111048](https://doi.org/10.1016/j.pnpbp.2024.111048).)*

## Scope and data handling

For research only. The examples generate synthetic data. No clinical data, model artifacts or rights to access or redistribute participant data are included. Refer to the article's data availability statement. Use only authorized, trusted local files. Keep participant codes, inputs, logs, workbooks and predictions in restricted storage outside this project.

## Python setup

Validated with CPython 3.12.10 on Windows. In a fresh virtual environment, run these commands from the project root. The pins reflect the validation environment and may differ from the original study.

```bash
python -m pip install -r requirements.txt
python -m pip check
python examples/demo_synthetic.py
python examples/test_safeguards.py
```

## MATLAB features and simulation

The routines use base MATLAB. Run the following from this project's root in MATLAB R2024b.

```matlab
addpath(genpath('matlab'),'examples')
test_mfe()
small = simulate_mfe_frequency_mapping(struct('durationS',0.8,'nRepeats',2,'maxScale',70));
```

The reduced run checks the computation only. Full settings use 1,000 realizations per frequency, 30 s at 1 kHz and 500 scales for 8, 12, 30 and 50 Hz. This is computationally intensive. The statistic is the first interior local maximum of the mean curve. The noise SD of 0.10, tolerance normalization and exact peak rule are implementation choices. The full curves and published peaks have not been independently reproduced.

For an authorized artifact-free 30 s segment sampled at 1 kHz, supply a channels-by-30000 numeric array and matching channel labels. Use the same segment for both measures.

```matlab
assert(size(eegData,2)==30000)
mfe = compute_band_scale_mfe(eegData,chanLabels);
rp = compute_regional_relative_power(eegData,chanLabels,1000);
row = array2table([mfe.values rp.values],'VariableNames',cellstr([mfe.featureNames rp.featureNames]));
```

- Fuzzy entropy uses all distinct template pairs, dimension 2, delay 1, Chebyshev distance and exponential membership with exponent 2. Tolerance is 0.15 times the original channel SD. The default uses vectors as printed. Local mean subtraction changes distances and remains available for sensitivity analysis through `struct('centerTemplates',true)` in both MFE routines.
- Regional estimates require every specified electrode. Theta, alpha, beta and gamma use scales 41–70, 30–40, 13–29 and 7–12. Relative power uses 57 overlapping 2 s FFT windows with 500 ms steps. The periodic Hann taper, averaged spectra and trapezoidal integration specify choices left open by the paper. The four bands partition 4–50 Hz. Regional ratios are square-root transformed after averaging.
- Acquisition, artifact correction, segment selection, demographic analysis, medication-adjusted statistics and clinical correlations are outside this package. Verify preprocessing and simulation assumptions independently.

## Classification and interpretation

Supply a CSV or Excel table with one row per participant, unique `ID`, binary `Group` (1 for schizophrenia and 0 for bipolar disorder) and prespecified finite numeric predictors only. The main analysis has 48 measures. The medication sensitivity analysis adds two dosage variables. Exclude all additional metadata.

```bash
python python/loocv_fisher_svm.py --help
python python/loocv_fisher_svm.py --input ../private/features.xlsx --max-features 20
```

The default `run_nested_loocv` selects subset size separately inside each leave-one-out training partition using up to three stratified inner folds. Scaling and Fisher ranking are refitted in each training fold. Accuracy determines subset size, then balanced accuracy, then the smaller subset. The sigmoid SVM uses balanced weights and C = 1. The example reports the median selected size. At least three participants per class are required.

The optional `run_loocv_fisher_svm` function evaluates progressively larger feature subsets and returns the results and the highest-scoring subset. That maximum reuses evaluation outcomes for selection and can be optimistic. The nested estimate need not match the paper. Neither method establishes external clinical validity.

## Methodological Attribution

- Multiscale coarse-graining follows Costa et al. (2005), *Physical Review E*, 71, 021906.
- Fuzzy entropy with exponential membership follows Chen et al. (2007), *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 15(2), 266–272, and Chen et al. (2009), *Medical Engineering & Physics*, 31, 61–68.

## Citation

```bibtex
@article{hwang2025tp,
  author  = {Hwang, Hyeon-Ho and Choi, Kang-Min and Kim, Sungkean and Lee, Seung-Hwan},
  title   = {Machine learning-based differentiation of schizophrenia and bipolar disorder using multiscale fuzzy entropy and relative power from resting-state {EEG}},
  journal = {Translational Psychiatry},
  year    = {2025},
  volume  = {15},
  number  = {1},
  pages   = {144},
  doi     = {10.1038/s41398-025-03354-y}
}
```

## License

The [MIT License](LICENSE) covers this project’s original source. External tools, articles and data retain their respective terms. See [CITATION.cff](CITATION.cff).

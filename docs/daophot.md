

### 1. Ensuring Point Sources for Zero-Point Calibration

To prevent extended sources (galaxies), blended stars, cosmic rays, and hot pixels from corrupting the photometric zero-point ($\text{ZP}$), the pipeline applies a multi-stage filtering protocol combining **Gaia catalog astrometric criteria** and **DAOPHOT/ALLSTAR PSF fit metrics**:

```
Gaia Reference Catalog ──► Magnitude & Astrometric Cuts ──┐
                                                           ├─► Spatial Match (d2d < 3.5")
ALLSTAR Photometry     ──► CHI & SHARP Stellarity Cuts  ──┘
                                                           ▼
                                               Sigma-Clipped ZP Mean
```

#### A. Gaia Catalogue Filtering (Astrometric & Photometric)

In Gaia (DR2/EDR3/DR3), true isolated point sources are isolated by:

1. **Magnitude Bounds**:
   - `REF_MAG_BRIGHT = 13.0`, `REF_MAG_FAINT = 19.5` (see [daophot_pipeline_standalone.py:L137-L139](../stages/stage5_daophot.py#L137-L139)). Avoids detector saturation and faint noise.
   - Max catalog photometric error: `REF_MAG_ERR_MAX = 0.08` mag.
2. **Astrometric Quality (RUWE & Excess Noise)**:
   - **RUWE** ($\le 1.4$, ideally $\le 1.25$): Renormalized Unit Weight Error. Point sources fit single-star astrometry. Values $> 1.4$ flag unresolved binaries or extended galaxy nuclei.
   - **Astrometric Excess Noise** (`astrometric_excess_noise < 1.0`): Extended objects produce high astrometric residuals.
   - **BP/RP Flux Excess Factor** ($C \approx 1.1 - 1.3$): Extended sources exhibit bloated blue/red spectrophotometric fluxes.

---

#### B. ALLSTAR PSF Diagnostics (`CHI` and `SHARP`)

Defined by Stetson (1987), ALLSTAR computes `CHI` and `SHARP` during profile fitting:

1. **`CHI` ($\chi$) — Goodness of Fit**:

   $$
   \chi = \sqrt{\frac{\sum_{i} \frac{(I_{\text{obs}, i} - I_{\text{fit}, i})^2}{\sigma_i^2}}{N_{\text{pix}} - N_{\text{params}}}}
   $$

   - **Ideal Star**: $\chi \approx 1.0$.
   - **Bad fit / blend / cosmic ray / non-stellar core**: $\chi \gg 1.0$.
   - **Pipeline Threshold**: `ZP_MAX_CHI = 2.0` (see [daophot_pipeline_standalone.py:L154](../stages/stage5_daophot.py#L154)). Rejects if $\text{CHI} > 2.0$.
2. **`SHARP` — Intrinsic Angular Width vs PSF**:

   $$
   \text{SHARP} \propto \frac{\text{Observed Central Peak}}{\text{PSF Core}}
   $$

   - **$\text{SHARP} \approx 0.0$**: Point source perfectly matching empirical PSF profile.
   - **$\text{SHARP} > +0.5$**: Broader than PSF $\to$ extended source (galaxy, unresolved pair, HII region).
   - **$\text{SHARP} < -0.5$**: Sharper than PSF $\to$ cosmic ray, hot/bad pixel.
   - **Pipeline Threshold**: `ZP_MAX_SHARP_ABS = 0.5` ($|\text{SHARP}| \le 0.5$, see [daophot_pipeline_standalone.py:L155](../stages/stage5_daophot.py#L155)).
3. **Residual Rejection**:

   - `ZP_MAX_MERR = 0.10`: Rejects faint detections with high fit error.
   - `SigmaClip(sigma=2.5, maxiters=5)` + `ZP_MAX_SCATTER_MAG = 0.20`: Strips lingering variable stars or undetected blends (see [daophot_pipeline_standalone.py:L2256-L2268](../stages/stage5_daophot.py#L2256-L2268)).

---

### 2. Upper Limit Calculation

When target fails detection criteria, upper limit gives highest flux a point source could have while escaping detection.

#### A. Empirical Background Uncertainty

Standard Poisson equation underestimates noise on stacked/resampled images due to pixel covariance. Pipeline measures empirical sky variance $\sigma_{\text{sky,emp}}$ inside sky annulus via sigma-clipping:

$$
\sigma_{\text{bkg,ap}} = \sigma_{\text{sky,emp}} \times \sqrt{N_{\text{ap}} \left(1 + \frac{N_{\text{ap}}}{N_{\text{ann}}}\right)}
$$

Where:

- $N_{\text{ap}} = \pi r_{\text{ap}}^2$ (aperture pixel area)
- $N_{\text{ann}}$ is number of pixels in background annulus
- Term $(1 + N_{\text{ap}} / N_{\text{ann}})$ accounts for finite annulus sample error.

#### B. Point-Source Effective Area

For Gaussian PSF with seeing $\text{FWHM}$:

$$
\sigma_{\text{PSF}} = \frac{\text{FWHM}}{2\sqrt{2\ln 2}} \approx \frac{\text{FWHM}}{2.35482}
$$

$$
\text{Area}_{\text{PSF}} = 2\pi \sigma_{\text{PSF}}^2 \approx 1.1331 \times \text{FWHM}^2
$$

#### C. Limiting Flux & Calibrated Magnitudes

Peak-detectable limiting flux at $3\sigma$ and $5\sigma$ Gaussian confidence:

$$
F_{3\sigma} = 3.0 \times \sigma_{\text{sky,emp}} \times \text{Area}_{\text{PSF}}
$$

$$
F_{5\sigma} = 5.0 \times \sigma_{\text{sky,emp}} \times \text{Area}_{\text{PSF}}
$$

Instrumental and calibrated standard upper limit magnitudes (see [daophot_pipeline_standalone.py:L451-L463](../stages/stage5_daophot.py#L451-L463)):

$$
m_{\text{inst}, 3\sigma} = 25.0 - 2.5 \log_{10}(F_{3\sigma})
$$

$$
m_{\text{cal}, 3\sigma} = m_{\text{inst}, 3\sigma} + \text{ZP}
$$

Reported as:

$$
\text{Mag} > m_{\text{cal}, 3\sigma} \quad (3\sigma \text{ Upper Limit})
$$

$$
\text{Mag} > m_{\text{cal}, 5\sigma} \quad (5\sigma \text{ Upper Limit})
$$

#### D. 4-Gate Detection Decision

Target declared `NON-DETECTION` $\to$ upper limit reported if ANY gate fails (see [daophot_pipeline_standalone.py:L470-L480](../stages/stage5_daophot.py#L470-L480)):

1. $F_{\text{net}} > 0$
2. $\text{SNR} = F_{\text{net}} / \sigma_{\text{flux}} \ge 3.0$
3. $\text{Peak}_{\text{sig}} = (I_{\text{peak}} - B_{\text{med}}) / \sigma_{\text{sky,emp}} \ge 3.5$
4. $\text{ZP}$ is finite



### 1. Breakdown of Mathematical Terms

In [daophot_pipeline_standalone.py:L402-L460](../stages/stage5_daophot.py#L402-L460):

| Variable / Code Symbol                                                                                                                                                     | Definition                                 | Physical Meaning                                                                                                                                                                                              |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`bkg_std`** ($\sigma_{\text{sky,emp}}$)                                                                                                                        | Empirical per-pixel sky standard deviation | Measured via iterative$3\sigma$-clipping inside local background annulus. Captures true noise floor (read noise, Poisson sky noise, flat-field residuals, pixel covariance from image stacking/resampling). |
| **`bkg_med`** ($B_{\text{med}}$)                                                                                                                                 | Local background median                    | Median sky level in ADU/pixel from sky annulus.                                                                                                                                                               |
| **`n_ap`** ($N_{\text{ap}}$)                                                                                                                                     | Aperture area in pixels                    | $N_{\text{ap}} = \pi r_{\text{ap}}^2$. Pixels inside target aperture.                                                                                                                                       |
| **`n_ann`** ($N_{\text{ann}}$) | Annulus area in pixels | Number of clean, unmasked pixels in local background annulus ($r_{\text{in}} < r < r_{\text{out}}$). |                                            |                                                                                                                                                                                                               |
| **`bkg_flux_err`** ($\sigma_{\text{bkg,ap}}$)                                                                                                                    | Total aperture background uncertainty      | $\sigma_{\text{bkg,ap}} = \sigma_{\text{sky,emp}} \times \sqrt{N_{\text{ap}} \left(1 + \frac{N_{\text{ap}}}{N_{\text{ann}}}\right)}$. Uncertainty in total background counts subtracted from aperture.      |
| **`area_psf`** ($\text{Area}_{\text{PSF}}$)                                                                                                                      | PSF effective Gaussian footprint           | $\text{Area}_{\text{PSF}} = 2\pi \sigma_{\text{PSF}}^2 \approx 1.1331 \times \text{FWHM}^2$. Pixel area occupied by Gaussian core.                                                                          |
| **`f_enc`**                                                                                                                                                        | Encircled energy fraction                  | Fraction of point source flux contained within$r_{\text{ap}}$.                                                                                                                                              |
| **`ZP`**                                                                                                                                                           | Photometric Zero Point                     | Instrumental-to-calibrated magnitude offset:$m_{\text{cal}} = m_{\text{inst}} + \text{ZP}$.                                                                                                                 |

---

### 2. Why the Annulus Term $(1 + N_{\text{ap}} / N_{\text{ann}})$ Matters

Subtracting background requires estimating mean background level $\bar{B}$ from annulus:

$$
\text{Var}(\bar{B}) = \frac{\sigma_{\text{sky,emp}}^2}{N_{\text{ann}}}
$$

Multiplying $\bar{B}$ by $N_{\text{ap}}$ pixels when subtracting introduces error:

$$
\text{Var}(\text{Aperture Background}) = N_{\text{ap}} \sigma_{\text{sky,emp}}^2 + N_{\text{ap}}^2 \left(\frac{\sigma_{\text{sky,emp}}^2}{N_{\text{ann}}}\right) = \sigma_{\text{sky,emp}}^2 N_{\text{ap}} \left(1 + \frac{N_{\text{ap}}}{N_{\text{ann}}}\right)
$$

Taking square root yields $\sigma_{\text{bkg,ap}}$. If $N_{\text{ann}}$ finite, uncertainty in sky level adds noise to photometry.

---

### 3. How It Gives the Correct Upper Limit

1. **Standard Poisson Formula Fails on Reduced Frames**:
   Ideal raw CCD equation $\sigma^2 = B/g + (\sigma_{\text{RN}}/g)^2$ assumes independent pixels. Stacked/drizzled frames have correlated noise, sky gradients, and fringing. Poisson equation underestimates noise by $3\times - 10\times$, fabricating fake detections out of noise spikes.
2. **Empirical Measurement Guarantees Ground Truth**:
   $\sigma_{\text{sky,emp}}$ measured on data array reflects true variance.
3. **PSF Peak Detectability**:
   For point source to be detected with Gaussian confidence ($3\sigma = 99.73\%$, $5\sigma = 99.99994\%$), central peak must stand above sky noise by $3\sigma_{\text{sky,emp}}$:

   $$
   F_{3\sigma} = 3.0 \times \sigma_{\text{sky,emp}} \times \text{Area}_{\text{PSF}}
   $$

   $$
   m_{\text{cal}, 3\sigma} = 25.0 - 2.5 \log_{10}(F_{3\sigma}) + \text{ZP}
   $$

   Any source fainter than $m_{\text{cal}, 3\sigma}$ merges into background noise.

---

### 4. Calculated at Target Position or Global 3-Sigma?

**Calculated locally at exact target position $(x_{\text{target}}, y_{\text{target}})$**, not global image scalar:

- Code samples circular aperture and annulus centered on target coordinates ([daophot_pipeline_standalone.py:L395-L404](../stages/stage5_daophot.py#L395-L404)).
- Local background $B_{\text{med}}$ and $\sigma_{\text{sky,emp}}$ vary across field (vignetting, stray light, galaxy halo, diffuse nebular background).
- Target near host galaxy core experiences higher $\sigma_{\text{sky,emp}} \to$ shallower upper limit (brighter limiting mag) than target in empty field.

Both $3\sigma$ and $5\sigma$ limits computed:

- $3\sigma$ (`ul_3sig_cal`): standard detection boundary ($S/N = 3$).
- $5\sigma$ (`ul_5sig_cal`): conservative threshold ($S/N = 5$).

---

### 5. Why Upper Limit Varies Across Different FITS Files

Limiting magnitude depends on image parameters:

$$
m_{\text{lim}} \propto \text{ZP} - 2.5 \log_{10}\left(3 \times \sigma_{\text{sky,emp}} \times \text{FWHM}^2\right)
$$

| Parameter                                        | Impact on Upper Limit                                                                                                   | Reason                                                                                                                               |
| :----------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- |
| **Seeing (FWHM)**                          | Poorer seeing$\to$ shallower limit (smaller mag)                                                                      | Flux spread over more pixels;$\text{Area}_{\text{PSF}} \propto \text{FWHM}^2$. Central peak drops relative to noise.               |
| **Exposure Time ($t_{\text{exp}}$)**     | Longer exposure$\to$ deeper limit (larger mag) | Signal accumulates faster than sky noise ($S/N \propto \sqrt{t}$). |                                                                                                                                      |
| **Stacking Count ($N_{\text{frames}}$)** | More stacked frames$\to$ deeper limit                                                                                 | Sky variance drops$\sigma_{\text{sky,emp}} \propto 1/\sqrt{N_{\text{frames}}}$. Depth increases by $\sim 1.25 \log_{10}(N)$ mag. |
| **Sky Background / Moon**                  | Bright sky (moon/twilight)$\to$ shallower limit                                                                       | Higher photon background increases$\sigma_{\text{sky,emp}}$.                                                                       |
| **Filter Band ($B, V, R, I$)**           | Band-dependent depth                                                                                                    | Sky is much brighter in$R, I$ than $B, V$; detector QE and atmospheric extinction differ.                                        |
| **Zero Point ($\text{ZP}$)**             | Higher transparency / lower airmass$\to$ deeper limit                                                                 | Higher ZP shifts magnitude scale fainter.                                                                                            |
| **Local Environment**                      | Host galaxy / crowded region$\to$ shallower limit                                                                     | Elevated local background variance$\sigma_{\text{sky,emp}}$ at target coordinates.                                                 |

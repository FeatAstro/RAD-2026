"""Detection of the significant features of a spectrum."""

from astropy.table import Column, Table

from ..continuum import normalise
from .measure import measure_feature
from .significance import (
    feature_windows,
    gaussian_kernel,
    join_saturated_parts,
    matched_filter_significance,
    relative_signal,
    split_blends,
    unresolved_line_sigma_in_pixels,
)

# TODO: flag telluric features (O2, H2O) with a `telluric` column
FEATURE_COLUMNS = (
    "wave",
    "wave_err",
    "wave_min",
    "wave_max",
    "depth",
    "ew",
    "ew_err",
    "snr",
)
# Printing format of every column. It changes only the display: the values
# keep full precision
DISPLAY_FORMAT = ".3f"
# The EW (trapezoid) and the centre (Gaussian fit) need at least two pixels.
# Narrower windows are single noisy pixels when the LSF is undersampled
# (STIS E140M: LSF sigma ~0.7 pixel)
MIN_WINDOW_PIXELS = 2


def find_features(spectrum, threshold=4.0, sign=-1):
    """Find the significant absorption (or emission) features of a spectrum.

    The EW is approximate: over the detection window it misses the far
    wings of a broad line (about 6% at SNR 50) and includes the wing under
    a split line (e.g. CaII K on H-epsilon). Remeasure it for the curve of
    growth.

    Parameters
    ----------
    spectrum : Spectrum
        With `continuum` fitted, `error` > 0 and `meta["fwhm_kms"]` (LSF
        FWHM, km/s). Pixels roughly uniform in velocity, as in SDSS.
    threshold : float
        Detection threshold, in sigma.
    sign : {-1, +1}
        -1 for absorption, +1 for emission.

    Returns
    -------
    features : astropy.table.Table
        One row per feature, columns FEATURE_COLUMNS (see
        `spectral_diag.detect`), sorted by wavelength.

    Raises
    ------
    ValueError
        If `wave` is not strictly increasing, `error` is not positive at
        every pixel or `meta["fwhm_kms"]` is missing.
    """
    spectrum.check_valid()
    signal, inverse_variance = relative_signal(spectrum, sign)
    kernel = gaussian_kernel(unresolved_line_sigma_in_pixels(spectrum))
    significance = matched_filter_significance(signal, inverse_variance, kernel)
    normalised_flux = normalise(spectrum, spectrum.continuum).flux
    windows = _line_windows(significance, normalised_flux, threshold)
    rows = [measure_feature(spectrum, window, sign) for window in windows]
    columns = [
        Column([row[name] for row in rows], name=name, format=DISPLAY_FORMAT)
        for name in FEATURE_COLUMNS
    ]
    return Table(columns)


# TODO: add a `blended` column for split features (agree with Gael): their EW
# needs a joint profile fit after identify
def _line_windows(significance, normalised_flux, threshold):
    """Feature windows, split so that each holds one resolved line.

    Parameters
    ----------
    significance : array
        From `matched_filter_significance`.
    normalised_flux : array
        Flux / continuum: a saturated trough is not split.
    threshold : float
        Detection threshold, in sigma.

    Returns
    -------
    windows : list of slice
        In increasing wavelength, each of at least MIN_WINDOW_PIXELS pixels.
    """
    windows = []
    for window in feature_windows(significance, threshold):
        parts = split_blends(significance, window, threshold)
        for part in join_saturated_parts(parts, normalised_flux):
            if part.stop - part.start >= MIN_WINDOW_PIXELS:
                windows.append(part)
    return windows

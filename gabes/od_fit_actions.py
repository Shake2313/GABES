"""Controls and entry defaults shared by the web and desktop OD fit."""

SCOPE_CHANNEL = "OD Channel..."
FAST_FIT = "Fast fitting"
PRECISE_FIT = "Precise fitting"
FIT_AND_APPLY = "Fit and apply"
RESET_ALIGNMENT = "Back to initial"
CANCEL = "Cancel"
DEFAULT_SCOPE_DENOISE = False
FIT_MODEL_KEY = "sas_csv_fit_model"
FIT_MODEL_CHOICES = ("Current OD model", "AutoOD fixed transit", "AutoOD beam transit")

# Desktop keys, canonical GABES keys, displayed-unit tolerances.
FIT_TOLERANCES = (
    ("cell_mm", "cell_mm", 1.0),
    ("temperature_c", "temp_c", 5.0),
    ("probe_mw", "probe_power_uw", 10.0),
    ("diameter_mm", "probe_waist_mm", 0.2),
    ("rb85_percent", "rb85_fraction", 5.0),
)

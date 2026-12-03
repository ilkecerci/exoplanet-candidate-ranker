-- Features that are available before a KOI is vetted.
-- Excluded on purpose because they leak the label:
--   koi_disposition (the label), koi_pdisposition (Kepler pipeline disposition), koi_score,
--   koi_fpflag_nt / _ss / _co / _ec (false-positive flags), kepler_name (only confirmed planets get a name).
-- Rows with missing features are not used for training or scoring: in the training data, 257 of the
-- 259 rows with missing values are false positives, so a model learns "missing data = false positive",
-- which reflects how the catalog was processed, not the physics of the signal.

DROP VIEW IF EXISTS koi_features;
CREATE VIEW koi_features AS
SELECT
    kepoi_name,
    koi_disposition,
    CASE koi_disposition
        WHEN 'CONFIRMED' THEN 1
        WHEN 'FALSE POSITIVE' THEN 0
    END AS label,
    koi_period,      -- orbital period (days)
    koi_duration,    -- transit duration (hours)
    koi_depth,       -- transit depth (ppm)
    koi_prad,        -- planet radius (Earth radii)
    koi_teq,         -- equilibrium temperature (K)
    koi_insol,       -- insolation flux (Earth = 1)
    koi_model_snr,   -- transit signal-to-noise ratio
    koi_impact,      -- impact parameter (> 1 means a grazing transit)
    koi_steff,       -- stellar effective temperature (K)
    koi_slogg,       -- stellar surface gravity (log10 cm/s^2)
    koi_srad,        -- stellar radius (Solar radii)
    koi_kepmag,      -- Kepler-band magnitude (brightness of the star)
    (koi_period IS NOT NULL AND koi_duration IS NOT NULL AND koi_depth IS NOT NULL
     AND koi_prad IS NOT NULL AND koi_teq IS NOT NULL AND koi_insol IS NOT NULL
     AND koi_model_snr IS NOT NULL AND koi_impact IS NOT NULL AND koi_steff IS NOT NULL
     AND koi_slogg IS NOT NULL AND koi_srad IS NOT NULL AND koi_kepmag IS NOT NULL) AS has_all_features
FROM koi_raw;

DROP VIEW IF EXISTS training_set;
CREATE VIEW training_set AS
SELECT * FROM koi_features WHERE label IS NOT NULL AND has_all_features = 1;

DROP VIEW IF EXISTS candidates;
CREATE VIEW candidates AS
SELECT * FROM koi_features WHERE koi_disposition = 'CANDIDATE' AND has_all_features = 1;

DROP VIEW IF EXISTS candidates_insufficient_data;
CREATE VIEW candidates_insufficient_data AS
SELECT * FROM koi_features WHERE koi_disposition = 'CANDIDATE' AND has_all_features = 0;
-- Features that are available before a KOI is vetted.
-- Excluded on purpose because they leak the label:
--   koi_disposition (the label), koi_pdisposition (Kepler pipeline disposition), koi_score,
--   koi_fpflag_nt / _ss / _co / _ec (false-positive flags), kepler_name (only confirmed planets get a name).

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
    koi_kepmag       -- Kepler-band magnitude (brightness of the star)
FROM koi_raw;

DROP VIEW IF EXISTS training_set;
CREATE VIEW training_set AS
SELECT * FROM koi_features WHERE label IS NOT NULL;

DROP VIEW IF EXISTS candidates;
CREATE VIEW candidates AS
SELECT * FROM koi_features WHERE koi_disposition = 'CANDIDATE';
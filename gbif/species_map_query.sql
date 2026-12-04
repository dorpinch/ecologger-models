SELECT
  speciesKey,
  species,
  kingdom,
  "class",
  GBIF_EQDGCode(0, decimalLatitude, decimalLongitude, 0) AS cell,
  COUNT(*) AS n
FROM occurrence
WHERE hasCoordinate = TRUE
  AND speciesKey IS NOT NULL
  AND occurrenceStatus = 'PRESENT'
  AND basisOfRecord IN ('HUMAN_OBSERVATION', 'OBSERVATION', 'MACHINE_OBSERVATION', 'PRESERVED_SPECIMEN', 'MATERIAL_SAMPLE', 'OCCURRENCE')
  AND (coordinateUncertaintyInMeters IS NULL OR coordinateUncertaintyInMeters <= 50000)
  AND NOT array_contains(issue, 'ZERO_COORDINATE')
  AND NOT array_contains(issue, 'COUNTRY_COORDINATE_MISMATCH')
GROUP BY
  speciesKey,
  species,
  kingdom,
  "class",
  GBIF_EQDGCode(0, decimalLatitude, decimalLongitude, 0)

# Hong Kong metro flood risk

This project records the connected Python workflows used to process rainfall scenarios, assess flood risk across the Hong Kong metro system and examine changes in system resilience.

The workflow begins with rainfall preparation and scenario visualisation, continues through station-level flood-risk analysis and concludes with resilience assessment.

## Data and paths

External rainfall, infrastructure and model-output datasets are excluded from the repository. Scripts use repository-relative locations by default; external data locations can be supplied through `HK_METRO_DATA_DIR` and `HK_METRO_MODEL_OUTPUT_DIR`. Rainfall visualisation inputs can be configured with the `HK_METRO_RAINFALL_SCENARIOS_FILE` and `HK_METRO_RAINFALL_SHEET` environment variables.

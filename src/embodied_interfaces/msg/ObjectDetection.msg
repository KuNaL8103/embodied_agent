# Single 2D object detection from a perception pass.
# Detection identifiers are frame-local and are not persistent object identities.
string detection_id
string label                    # Canonical category label (fixed configuration)
string matched_query            # Original requested query phrase associated with detection
string model_text_label         # Raw model text label retained for debugging
float32 confidence              # Finite score in [0.0, 1.0]
float32[4] bbox_xyxy            # Source-image pixels [x_min, y_min, x_max, y_max], top-left origin
float32 bbox_area_px
bool mask_valid                 # True only for a verified instance segmentation mask
uint32 mask_width
uint32 mask_height
uint32[] mask_rle_counts        # Row-major RLE, background-first alternating runs; empty = empty mask
uint32 mask_area_px
float32 mask_area_fraction
float32 mask_quality            # Model predicted quality estimate (not measured IoU)
string color                    # Deterministic predicted color label or "unknown"
float32 color_confidence
bool color_unknown
bool color_ambiguous
bool border_truncated
string[] flags                  # Quality flags, e.g. ambiguous_query, segmentation_failed
string source                   # grounding_dino, grounding_dino_box_only, or classical_region
string source_observation_id    # Source observation identity; matches result source_observation_id
string segmentation_failure     # Empty when a verified mask exists
bool ambiguous
string ambiguity_reason
string[] ambiguity_candidate_ids
float32[] ambiguity_candidate_scores

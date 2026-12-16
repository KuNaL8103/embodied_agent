# Single 2D object detection from a perception pass (provisional v0).
string detection_id
string label
float32 confidence      # Finite score in [0.0, 1.0]
float32[4] bbox_xyxy    # Pixels [x_min, y_min, x_max, y_max] in the source image
float32 mask_area_fraction

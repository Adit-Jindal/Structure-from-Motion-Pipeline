## Possible mistakes / suggestions:
- SIFT does not do cross checking while matching descriptors, so multiple matching is possible without proper constraints
- Saving all outputs as files rather than temporary outputs
- In the SfM map, keep updating descriptors, or keep a small dynamic set of the best ones with their mean as the representative
- Trees are being used as key points
- Use per-grid-feature-limiting, RANSAC filetering, minimum track length (since man made objects have edges longer than naturals)


Steps:
- run sfm pipeline
    - extract features
    - match features : save into database
    - incremental mapping
    - reconstruction object returned is like a dictionary with :
        - 3D points
- build lookup
    - use database queries for speed
    - map points (3D) to descriptors
    - each 3D point has multiple instances across images, called tracks
    - For each track instance, add the descriptor to the list for that 3D point (map)
    - finally, for each point, take the mean of all descriptors in its list, and add them to the final_desc_list (in order)
    - Build FLANN KD Tree for speed
- visualisation, using points and camaera positions
## Possible mistakes / suggestions:
- SIFT does not do cross checking while matching descriptors, so multiple matching is possible without proper constraints
- Saving all outputs as files rather than temporary outputs
- In the SfM map, keep updating descriptors, or keep a small dynamic set of the best ones with their mean as the representative
- Trees are being used as key points
- Use per-grid-feature-limiting, RANSAC filetering, minimum track length (since man made objects have edges longer than naturals)